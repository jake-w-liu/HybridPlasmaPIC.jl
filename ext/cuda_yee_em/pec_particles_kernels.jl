# Each signed Float64 atom contributes at most four base-2^24 digits.
# Integer accumulation makes a slot independent of block scheduling.
const _CYP_DIGIT = 24
const _CYP_MASK = (UInt64(1) << _CYP_DIGIT) - UInt64(1)
const _CYP_BINS = 90

@inline function _cyp_bin_add!(bins, stride, slot, value, first_bin = 0)
    iszero(value) && return nothing
    raw = reinterpret(UInt64, value)
    exponent = Int((raw >> 52) & UInt64(0x7ff))
    significand = (raw & UInt64(0x000f_ffff_ffff_ffff)) | (UInt64(1) << 52)
    base, offset = divrem(exponent - 1, _CYP_DIGIT)
    base -= first_bin
    sign = (raw >> 63) == 0 ? Int64(1) : Int64(-1)
    # The unshifted mantissa has 53 bits. Splitting before shifting keeps
    # all its bits in UInt64 even when offset is 23.
    lo = (significand & _CYP_MASK) << offset
    hi = ((significand >> _CYP_DIGIT) << offset) | (lo >> _CYP_DIGIT)
    for k = 0:3
        digit = k == 0 ? lo & _CYP_MASK : (hi >> ((k - 1) * _CYP_DIGIT)) & _CYP_MASK
        if digit != 0
            CUDA.atomic_add!(pointer(bins, slot + (base + k) * stride), sign * Int64(digit))
        end
    end
    return nothing
end

@inline function _cyp_bin_window(bins, stride, slot, ::Val{N}) where {N}
    carry = Int64(0)
    @inbounds for k = 0:(N-1)
        carry = (carry + bins[slot+k*stride]) >> _CYP_DIGIT
    end
    sign = carry < 0 ? Int64(-1) : Int64(1)
    carry = Int64(0)
    a = b = c = UInt64(0)
    high = second = third = fourth = UInt64(0)
    index = -1
    sticky = tail = false
    @inbounds for k = 0:(N-1)
        raw = carry + sign * bins[slot+k*stride]
        carry = raw >> _CYP_DIGIT
        digit = UInt64(raw & Int64(_CYP_MASK))
        if digit != 0
            index = k
            high, second, third, fourth = digit, a, b, c
            sticky = tail
        end
        tail |= c != 0
        a, b, c = digit, a, b
    end
    return sign, index, high, second, third, fourth, sticky
end

@inline function _cyp_bin_value(bins, stride, slot)
    sign, index, high, second, third, fourth, sticky =
        _cyp_bin_window(bins, stride, slot, Val(_CYP_BINS))
    index < 0 && return 0.0

    # Recover the leading 53 bits and one round bit. The lower bins
    # contribute only to the sticky bit for ties-to-even.
    lead = 63 - leading_zeros(high)
    bit = index * _CYP_DIGIT + lead
    bit < 52 && return NaN                  # Subnormal represented sum.
    bit > 2097 && return NaN                # Overflow before rounding.
    shift = 52 - lead
    cut = 48 - shift
    significant = (high << shift) | (second << (shift - 24))
    if cut > 0
        significant |= third >> cut
        roundbit = (third >> (cut - 1)) & UInt64(1)
        sticky |= fourth != 0 || (third & ((UInt64(1) << (cut - 1)) - UInt64(1))) != 0
    else
        significant |= (third << (-cut)) | (fourth >> (24 + cut))
        roundbit = (fourth >> (23 + cut)) & UInt64(1)
        sticky |= (fourth & ((UInt64(1) << (23 + cut)) - UInt64(1))) != 0
    end
    if roundbit != 0 && (sticky || isodd(significant))
        significant += UInt64(1)
        if significant == (UInt64(1) << 53)
            significant >>= 1
            bit += 1
            bit > 2097 && return NaN
        end
    end
    expbits = UInt64(bit - 51) << 52
    signbits = sign < 0 ? UInt64(1) << 63 : UInt64(0)
    return reinterpret(Float64, signbits | expbits | (significant & UInt64(0x000f_ffff_ffff_ffff)))
end

function _cyp_bins_to_vector!(status, out, bins, stride, offset, count)
    i = _ch_index()
    if i <= count
        value = _cyp_bin_value(bins, stride, offset + i)
        _ch_supported(value) || _ch_flag!(status, 2, i, 1)
        @inbounds out[i] = value
    end
    return nothing
end

@inline function _cyp_coordinate(x, L, dx, n)
    # The right plate is inclusive. Only an exact interior plane belongs
    # to its right cell. Division can round a point on the left onto the
    # plane, where using the other face field gives a different force.
    s = x == L ? Float64(n) : CUDA.div_rn(x, dx)
    valid = _ch_supported(s) && 0 <= s <= n
    cell = valid ? min(unsafe_trunc(Int, s) + 1, n) : 1
    # The difference of x and an integer multiple of dx lies on the
    # subnormal lattice, so a single rounded FMA preserves its sign.
    if cell > 1 && s == Float64(cell - 1) && CUDA.fma_rn(-s, dx, x) < 0.0
        cell -= 1
    end
    return s, cell, CUDA.sub_rn(s, Float64(cell - 1)), valid
end

@inline function _cyp_kick(E, B, v, cell, f, qm, half, mover)
    ey, oky = _cye_node_gather(E[2], cell, cell + 1, f)
    ez, okz = _cye_node_gather(E[3], cell, cell + 1, f)
    @inbounds begin
        e = (E[1][cell], ey, ez)
        b = (0.0, B[1][cell], B[2][cell])
    end
    if mover !== nothing
        (; c, light, power, electric, magnetic) = mover
        # A neutral marker must keep its incoming velocity bitwise, even
        # if the gathered fields would trigger a proper-velocity conversion.
        if iszero(electric) && iszero(magnetic)
            _, _, admitted = _cye_rel_beta(v, c)
            return v, oky && okz && admitted
        end
        result, valid = _cye_rel_kick(v, e, b, electric, magnetic, c, light, power)
        return result, oky && okz && valid
    end
    # An overflowing squared rotation can give a finite identity kick
    # when the particle should turn back toward a plate.
    result, parts = _CH._boris_kick_parts(v..., e..., b..., qm, half, _CUDARNOps())
    valid = _CH._boris_kick_in_range(result, parts, v..., qm, half)
    return result, oky && okz && valid && all(_ch_supported, result)
end

@inline function _cyp_charge!(bins, layout, offset, cell, f, q)
    lower, okl = _cye_product(q, CUDA.sub_rn(1.0, f))
    upper, oku = _cye_product(q, f)
    okl && oku || return false
    _cyp_bin_add!(bins, layout.stride, offset + cell, lower)
    _cyp_bin_add!(bins, layout.stride, offset + cell + 1, upper)
    return true
end

@inline function _cyp_lorentz(v, mover)
    mover === nothing && return 1.0, true
    _, beta2, admitted = _cye_rel_beta(v, mover.c)
    admitted || return 1.0, false
    g = _cye_rel_gamma(v, beta2, mover.light, mover.power)
    return g, _ch_supported(g) && g >= 1
end

@inline function _cyp_kinetic(v, mw, mover)
    x, okx = _cye_product(v[1], v[1])
    y, oky = _cye_product(v[2], v[2])
    z, okz = _cye_product(v[3], v[3])
    speed2 = CUDA.add_rn(CUDA.add_rn(x, y), z)
    if mover !== nothing
        # c²(γ-1) = |v|² γ/(1+1/γ) also resolves the slow limit.
        gamma, admissible = _cyp_lorentz(v, mover)
        factor = CUDA.div_rn(gamma, CUDA.add_rn(1.0, CUDA.div_rn(1.0, gamma)))
        scaled, okm = _cye_product(mw, factor)
        k, ok = _cye_product(scaled, speed2)
        return k, admissible && ok && okx && oky && okz && okm
    end
    half_mass, okm = _cye_product(0.5, mw)
    k, ok = _cye_product(half_mass, speed2)
    return k, ok && okx && oky && okz && okm
end

@inline function _cyp_flight(x, vx, h, L, dx)
    vx == 0.0 && return x, vx, x, h, 0.0, 0, true
    speed = abs(vx)
    travel, moved = _cye_product(speed, h)
    moved && travel < dx || return x, vx, x, h, 0.0, 0, false
    left = vx < 0.0
    # If the right wall can be reached under the one-cell motion cap,
    # x >= L/2 and Sterbenz subtraction makes the opening gap exact.
    close = left || x >= L / 2
    gap = left ? x : CUDA.sub_rn(L, x)
    hit = false
    if close && travel >= gap
        if travel == gap
            # With this exponent bound the full product-minus-gap residual
            # fits above the smallest subnormal bit, so zero certifies equality.
            gap >= 0x1p-960 || return x, vx, x, h, 0.0, 0, false
            hit = CUDA.fma_rn(speed, h, -gap) >= 0.0
        else
            hit = true
        end
    end
    if !hit
        y = CUDA.fma_rn(vx, h, x)
        # A rounded free endpoint may not silently move the contact to
        # the following step. Reject an unresolved distinction at a plate.
        valid = _ch_supported(y) && (left ? 0 < y <= L : 0 <= y < L)
        return y, vx, y, h, 0.0, 0, valid
    end
    overrun = CUDA.fma_rn(speed, h, -gap)
    first = CUDA.div_rn(gap, speed)
    last = CUDA.sub_rn(h, first)
    wall = left ? 0.0 : L
    y = left ? overrun : CUDA.sub_rn(L, overrun)
    valid =
        _ch_supported(y) &&
        _ch_supported(first) &&
        _ch_supported(last) &&
        _ch_supported(overrun) &&
        0 <= y <= L &&
        first >= 0 &&
        last >= 0 &&
        (overrun == 0.0 ? travel == gap : last > 0.0 && y != wall)
    return y, -vx, wall, first, last, left ? 1 : 2, valid
end

@inline function _cyp_normal_leg!(bins, layout, x0, x1, i0, i1, q)
    lo, hi = minmax(x0, x1)
    first, last = minmax(i0, i1)
    last - first <= 2 || return false
    signed = x1 >= x0 ? q : -q
    @inbounds for i = first:last
        a = max(lo, Float64(i - 1))
        b = min(hi, Float64(i))
        if b > a
            amount, valid = _cye_product(signed, CUDA.sub_rn(b, a))
            valid || return false
            _cyp_bin_add!(bins, layout.stride, layout.Ix + i, amount)
        end
    end
    return true
end

@inline function _cyp_transverse_piece!(bins, layout, i, span, f, jy, jz)
    upper, oku = _cye_product(span, f)
    lower, okl = _cye_product(span, CUDA.sub_rn(1.0, f))
    y0, a = _cye_product(jy, lower)
    y1, b = _cye_product(jy, upper)
    z0, c = _cye_product(jz, lower)
    z1, d = _cye_product(jz, upper)
    oku && okl && a && b && c && d || return false
    _cyp_bin_add!(bins, layout.stride, layout.Iy + i, y0)
    _cyp_bin_add!(bins, layout.stride, layout.Iz + i, z0)
    _cyp_bin_add!(bins, layout.stride, layout.Iy + i + 1, y1)
    _cyp_bin_add!(bins, layout.stride, layout.Iz + i + 1, z1)
    return true
end

@inline function _cyp_path_piece(lo, hi, i, duration, first, last, physical)
    edge = Float64(i - 1)
    a = max(lo, edge)
    b = min(hi, Float64(i))
    if first < last && (lo == Float64(first) || hi == Float64(last - 1))
        # Either or both endpoints can divide to the plane. Resolve the
        # crossing time from the physical gaps even if lo == hi. A piece
        # compressed onto the plane still carries its share of the force
        # and transverse current, all at the common node.
        x0, x1, dx = physical
        left, right = minmax(x0, x1)
        # A drift just short of dx can round its end beyond a second
        # plane. In that case the middle cell spans exactly dx.
        gap = if i == first
            CUDA.fma_rn(Float64(i), dx, -left)
        elseif i == last
            CUDA.fma_rn(-edge, dx, right)
        else
            dx
        end
        fraction = CUDA.div_rn(gap, CUDA.sub_rn(right, left))
    else
        lo == hi && return duration, CUDA.sub_rn(lo, edge), true
        b <= a && return 0.0, 0.0, true
        distance = CUDA.sub_rn(hi, lo)
        fraction = CUDA.div_rn(CUDA.sub_rn(b, a), distance)
    end
    span, valid = _cye_product(duration, fraction)
    fa, fb = CUDA.sub_rn(a, edge), CUDA.sub_rn(b, edge)
    f = CUDA.mul_rn(0.5, CUDA.add_rn(fa, fb))
    return span, f, valid
end

@inline function _cyp_transverse_leg!(bins, layout, x0, x1, i0, i1, duration, jy, jz, physical)
    iszero(duration) && return true
    lo, hi = minmax(x0, x1)
    first, last = minmax(i0, i1)
    last - first <= 2 || return false
    for i = first:last
        span, f, valid = _cyp_path_piece(lo, hi, i, duration, first, last, physical)
        valid || return false
        iszero(span) && continue
        _cyp_transverse_piece!(bins, layout, i, span, f, jy, jz) || return false
    end
    return true
end

function _cyp_seed_particles!(status, bins, layout, x, v, weight, q, m, L, dx, mover, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            at, w = x[p], weight[p]
            u = (v[1][p], v[2][p], v[3][p])
        end
        _, cell, f, chart = _cyp_coordinate(at, L, dx, layout.n)
        charge, okq = _cye_product(q, w)
        mass, okm = _cye_product(m, w)
        k, okk = _cyp_kinetic(u, mass, mover)
        valid =
            chart &&
            _ch_supported(at) &&
            0 <= at <= L &&
            _ch_supported(w) &&
            w >= 0 &&
            all(_ch_supported, u) &&
            okq &&
            okm &&
            okk
        if valid && _cyp_charge!(bins, layout, layout.newQ, cell, f, charge)
            _cyp_bin_add!(bins, layout.stride, layout.tally + 1, abs(charge))
            _cyp_bin_add!(bins, layout.stride, layout.tally + 3, k)
        else
            _ch_flag!(status, 1, p, 1)
        end
    end
    return nothing
end

function _cyp_drift!(
    status,
    bins,
    layout,
    xout,
    vout,
    x,
    v,
    w,
    q,
    m,
    qm,
    E,
    B,
    h,
    L,
    dx,
    mover,
    trial,
    count,
)
    p = _ch_index()
    if p <= count
        @inbounds begin
            at, weight = x[p], w[p]
            u = (v[1][p], v[2][p], v[3][p])
        end
        start, i, fi, chart = _cyp_coordinate(at, L, dx, layout.n)
        charge, okq = _cye_product(q, weight)
        mass, okm = _cye_product(m, weight)
        kinetic, okk = _cyp_kinetic(u, mass, mover)
        if !(
            chart &&
            _ch_supported(at) &&
            0 <= at <= L &&
            _ch_supported(weight) &&
            weight >= 0 &&
            all(_ch_supported, u) &&
            okq &&
            okm &&
            okk
        )
            _ch_flag!(status, 1, p, 1)
            return nothing
        end
        if trial === nothing
            drift, kick_ok = _cyp_kick(E, B, u, i, fi, qm, h / 2, mover)
        else
            drift, _, _, kick_ok = _cyp_mid_velocity(u, trial, p, mover)
        end
        y, vx, hit, first, last, side, flight_ok = _cyp_flight(at, drift[1], h, L, dx)
        finish, j, fj, end_ok = _cyp_coordinate(y, L, dx, layout.n)
        contact, k, _, hit_ok = _cyp_coordinate(hit, L, dx, layout.n)
        if !(
            kick_ok &&
            flight_ok &&
            end_ok &&
            hit_ok &&
            _cyp_charge!(bins, layout, layout.oldQ, i, fi, charge) &&
            _cyp_charge!(bins, layout, layout.newQ, j, fj, charge) &&
            _cyp_normal_leg!(bins, layout, start, finish, i, j, charge)
        )
            _ch_flag!(status, 3, p, 1)
            return nothing
        end
        vy, oky = _cye_product(charge, drift[2])
        vz, okz = _cye_product(charge, drift[3])
        jy, jz = CUDA.div_rn(vy, dx), CUDA.div_rn(vz, dx)
        j_ok =
            oky &&
            okz &&
            _ch_supported(jy) &&
            _ch_supported(jz) &&
            (iszero(vy) || !iszero(jy)) &&
            (iszero(vz) || !iszero(jz))
        incoming, outgoing = (at, hit, dx), (hit, y, dx)
        if !(
            j_ok &&
            _cyp_transverse_leg!(bins, layout, start, contact, i, k, first, jy, jz, incoming) &&
            _cyp_transverse_leg!(bins, layout, contact, finish, k, j, last, jy, jz, outgoing)
        )
            _ch_flag!(status, 3, p, 2)
            return nothing
        end
        _cyp_bin_add!(bins, layout.stride, layout.tally + 1, abs(charge))
        _cyp_bin_add!(bins, layout.stride, layout.tally + 2, kinetic)
        if trial === nothing && side != 0
            gamma, admitted = _cyp_lorentz(drift, mover)
            inertia, okg = _cye_product(mass, gamma)
            impulse, oki = _cye_product(inertia, CUDA.sub_rn(drift[1], vx))
            if !(admitted && okg && oki)
                _ch_flag!(status, 3, p, 3)
                return nothing
            end
            _cyp_bin_add!(bins, layout.stride, layout.tally + 3 + side, impulse)
            _cyp_bin_add!(bins, layout.stride, layout.tally + 5 + side, 1.0)
        end
        @inbounds begin
            xout[p] = y
            if trial === nothing
                vout[1][p], vout[2][p], vout[3][p] = vx, drift[2], drift[3]
            end
        end
    end
    return nothing
end

function _cyp_finish!(status, bins, layout, x, v, weight, m, qm, E, B, half, L, dx, mover, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            _, i, f, chart = _cyp_coordinate(x[p], L, dx, layout.n)
            u = (v[1][p], v[2][p], v[3][p])
            mass, okm = _cye_product(m, weight[p])
        end
        final, okv = _cyp_kick(E, B, u, i, f, qm, half, mover)
        energy, okk = _cyp_kinetic(final, mass, mover)
        if !(chart && okm && okv && okk)
            _ch_flag!(status, 4, p, 1)
            return nothing
        end
        _cyp_bin_add!(bins, layout.stride, layout.tally + 3, energy)
        @inbounds v[1][p], v[2][p], v[3][p] = final
    end
    return nothing
end

function _cyp_gauss_rhs!(status, out, Q, count)
    i = _ch_index()
    if i <= count
        @inbounds out[i] = i == 1 ? 0.0 : Q[i]
    end
    return nothing
end

function _cyp_gauss_bias!(status, Ex, scan, left, count)
    i = _ch_index()
    if i <= count
        @inbounds x = CUDA.add_rn(scan[i], left)
        _ch_supported(x) || _ch_flag!(status, 2, i, 1)
        @inbounds Ex[i] = x
    end
    return nothing
end

function _cyp_axial_field!(status, out, previous, impulse, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            e = iszero(impulse[i]) ? previous[i] : CUDA.sub_rn(previous[i], impulse[i])
            _ch_supported(e) || _ch_flag!(status, 2, i, 1)
            out[i] = e
        end
    end
    return nothing
end

function _cyp_residuals!(status, gauss, continuity, E, Q, oldQ, Ix, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            left = i == 1 ? 0.0 : Ix[i-1]
            right = i == count ? 0.0 : Ix[i]
            g = i == 1 || i == count ? 0.0 : CUDA.sub_rn(CUDA.sub_rn(E[i], E[i-1]), Q[i])
            c = CUDA.add_rn(CUDA.sub_rn(Q[i], oldQ[i]), CUDA.sub_rn(right, left))
            isfinite(g) && isfinite(c) || _ch_flag!(status, 2, i, 2)
            gauss[i], continuity[i] = abs(g), abs(c)
        end
    end
    return nothing
end

@inline function _cyp_field_term!(bins, layout, slot, x, factor)
    x2, okx = _cye_product(x, x)
    k, okk = _cye_product(x2, factor)
    okx && okk || return false
    _cyp_bin_add!(bins, layout.stride, layout.tally + slot, k)
    return true
end

function _cyp_energy!(status, bins, layout, E, B, oldE, oldB, I, dx, electric, magnetic, count)
    i = _ch_index()
    if i <= count
        valid = true
        @inbounds for c = 1:3
            if c != 1 || i < count
                e0, e1 = oldE[c][i], E[c][i]
                valid &= _cyp_field_term!(bins, layout, 8, e0, electric)
                valid &= _cyp_field_term!(bins, layout, 9, e1, electric)
                work_half = CUDA.add_rn(CUDA.mul_rn(0.5, e0), CUDA.mul_rn(0.5, e1))
                w, okw = _cye_product(work_half, I[c][i])
                work, ok = _cye_product(dx, w)
                if okw && ok
                    _cyp_bin_add!(bins, layout.stride, layout.tally + 10, work)
                else
                    valid = false
                end
            end
        end
        if i < count
            @inbounds for c = 1:2
                valid &= _cyp_field_term!(bins, layout, 8, oldB[c][i], magnetic)
                valid &= _cyp_field_term!(bins, layout, 9, B[c][i], magnetic)
            end
        end
        valid || _ch_flag!(status, 2, i, 4)
    end
    return nothing
end

function _cyp_plates!(status, out, E, Q, count)
    i = _ch_index()
    if i <= count
        @inbounds value = i == 1 ? CUDA.sub_rn(E[1], Q[1]) : CUDA.sub_rn(-E[end], Q[end])
        _ch_supported(value) || _ch_flag!(status, 2, i, 5)
        @inbounds out[i] = value
    end
    return nothing
end
