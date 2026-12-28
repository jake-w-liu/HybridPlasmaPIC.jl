# For nonnegative Float64 magnitudes the bit ordering is the numerical
# ordering. Words four and five reduce maxima without rounding, including
# subnormal equation residuals. The first three remain the error record.
# The final two mark the extent of unresolved current components or,
# during the endpoint check, the occupied signed work bins.
@inline function _ciy_maximum!(status, slot, value)
    CUDA.atomic_max!(pointer(status, slot), reinterpret(Int64, abs(value)))
    return nothing
end
@inline _cie_constraint!(status, ::Nothing, i, value, slot) = _ciy_maximum!(status, slot, value)

# The digit kernels finish on this stream before the constraint check.
# Locate the occupied bins across all five metrics, including slots whose
# signed digits cancel only after carrying. Even a two-cell mesh scans all
# bins. Reversing the lower index leaves zero as the empty sentinel.
@inline function _ciy_work_span!(status, digits, i, n)
    for k = i:n:_CYP_BINS
        active = false
        @inbounds for d = 1:5
            active |= !iszero(digits[5*(k-1)+d])
        end
        if active
            CUDA.atomic_max!(pointer(status, 6), Int64(_CYP_BINS + 1 - k))
            CUDA.atomic_max!(pointer(status, 7), Int64(k))
        end
    end
    return nothing
end

# Preserve the rounded receipt but also check Gauss and continuity from
# the stored operands. A rounded spacing-density product, for example,
# can make a nonzero Gauss defect disappear before the subtraction.
function _ciy_endpoint_constraints!(status, rho0, rho1, E, I, dx, atol, rtol, digits, n)
    _cie_constraints!(status, nothing, nothing, rho0, rho1, E, I, dx, atol, rtol, n)
    i = _ch_index()
    if i <= n
        digits === nothing || _ciy_work_span!(status, digits, i, n)
        j = _cye_previous(i, n)
        @inbounds begin
            divergence = _ciy_difference(_ciy_exact(E[i]), _ciy_exact(E[j]))
            enclosed = _ciy_scale(dx, _ciy_exact(rho1[i]))
            change = _ciy_difference(_ciy_exact(rho1[i]), _ciy_exact(rho0[i]))
            source = _ciy_scale(dx, change)
            inflow = _ciy_difference(_ciy_exact(I[j]), _ciy_exact(I[i]))
            _ciy_balance_ok(divergence, enclosed, atol, rtol) &&
                _ciy_balance_ok(source, inflow, atol, rtol) || _ch_flag!(status, 6, i, 2)
        end
    end
    return nothing
end

# One normal Float64 contributes at most one signed 24-bit digit per bin.
# A grid has fewer than 2^31 cells, so no bin needs more than 55 magnitude bits.
function _ciy_sum_digits!(status, digits, rows, offset, stride, count)
    i = _ch_index()
    if i <= count
        @inbounds for d = 1:length(rows)
            value = rows[d][i]
            if _ch_supported(value)
                _cyp_bin_add!(digits, stride, offset + d, value)
            else
                _ch_flag!(status, 5, i, d)
            end
        end
    end
    return nothing
end

# Openings and endpoints are sorted separately, since charge must be a
# deterministic function of the public coordinates, even after a crossing.
function _ciy_keys!(status, keys, x, L, dx, n, count)
    p = _ch_index()
    if p <= count
        @inbounds cell, _, valid = _cye_location(_CH.PCS(), x[p], L, dx, n)
        if valid
            @inbounds keys[p] = (UInt64(_cie_cell(cell, n)) << 32) | UInt64(p)
        else
            # Sort past the end of the last bin. The final status check
            # rejects this transaction before the charge is used.
            @inbounds keys[p] = typemax(UInt64)
            _ch_flag!(status, 3, p, 1)
        end
    end
    return nothing
end

# Each node carries the historical sum, a second word for its rounding
# errors, and outward bounds on what the second word could not hold.
# An accepted sum must resolve dx*rho to both a small rounding error and
# the solver's tolerance. Preserve the original bits whenever they pass.
@inline function _ciy_charge_resolved(density, error, dx, atol, rtol)
    scale = max(1.0, CUDA.mul_rm(dx, abs(density)))
    limit = min(CUDA.mul_rm(16eps(Float64), scale), CUDA.fma_rm(rtol, scale, atol))
    return _ch_supported(density) && isfinite(error) && CUDA.mul_rp(dx, error) <= limit
end

@inline function _ciy_charge_total(density, tail, lo, hi, dx, atol, rtol)
    if _ciy_charge_resolved(density, _ciy_abs_bound((tail, lo, hi)), dx, atol, rtol)
        return density, true
    end
    main, lost = _cx_two_sum(density, tail)
    lower, upper = CUDA.add_rm(lost, lo), CUDA.add_rp(lost, hi)
    corrected = CUDA.add_rn(main, CUDA.add_rn(lost, lo))
    gap = _ciy_difference((main, lower, upper), _ciy_exact(corrected))
    return corrected, _ciy_charge_resolved(corrected, _ciy_abs_bound(gap), dx, atol, rtol)
end

@inline function _ciy_charge_part(x, w, q, L, dx, n, k)
    _, f, located = _cye_location(_CH.PCS(), x, L, dx, n)
    nodes, _, resolved = _dyee_pcs_weights(f, _cye_sum, _cye_product)
    _, load, loaded = _cye_charge_density(q, w, dx)
    part, multiplied = _cye_product(nodes[k], load)
    return part, located && resolved && loaded && multiplied
end

function _ciy_charge!(
    status,
    rho,
    source,
    errors,
    first,
    last,
    x,
    w,
    q,
    keys,
    offsets,
    L,
    dx,
    atol,
    rtol,
    n,
)
    i = _ch_index()
    if i <= n
        @inbounds begin
            density = source isa Float64 ? source : source[i]
            tail, lo, hi = first ? (0.0, 0.0, 0.0) : (errors[1][i], errors[2][i], errors[3][i])
            for k = 1:4
                bin = _cie_cell(i - 1 + 2 - k, n)
                for row = offsets[bin]:(offsets[bin+1]-1)
                    p = _cie_row(keys[row])
                    part, valid = _ciy_charge_part(x[p], w[p], q, L, dx, n, k)
                    _, lost = _cx_two_sum(density, part)
                    density, added = _cye_sum(density, part)
                    tail, rest = _cx_two_sum(tail, lost)
                    lo, hi = CUDA.add_rm(lo, rest), CUDA.add_rp(hi, rest)
                    added &= isfinite(lo) && isfinite(hi)
                    if !(valid && added)
                        # A later population can execute before the host
                        # checks the failure. Supply valid private scratch.
                        rho[i] = 0.0
                        errors[1][i], errors[2][i], errors[3][i] = 0.0, 0.0, 0.0
                        _ch_flag!(status, 5, p, 1)
                        return nothing
                    end
                end
            end
            if last
                density, ok = _ciy_charge_total(density, tail, lo, hi, dx, atol, rtol)
                if !ok
                    density = NaN
                    _ciy_maximum!(status, 4, Float64(i))
                    _ciy_maximum!(status, 5, Float64(n + 1 - i))
                end
            else
                errors[1][i], errors[2][i], errors[3][i] = tail, lo, hi
            end
            rho[i] = density
        end
    end
    return nothing
end

# Retry only nodes for which the secondary sum could not certify the
# result. The original keys and offsets for every population are still
# live. Each contribution was checked in the ordered pass.
function _ciy_charge_digits!(
    status,
    digits,
    rho,
    source,
    offset,
    x,
    w,
    q,
    keys,
    offsets,
    L,
    dx,
    n,
    width,
)
    j = _ch_index()
    i = j + offset
    @inbounds if j <= width && isnan(rho[i])
        if source !== nothing
            seed = source isa Float64 ? source : source[i]
            _cyp_bin_add!(digits, width, j, seed)
        end
        for k = 1:4
            bin = _cie_cell(i - 1 + 2 - k, n)
            for row = offsets[bin]:(offsets[bin+1]-1)
                p = _cie_row(keys[row])
                part, valid = _ciy_charge_part(x[p], w[p], q, L, dx, n, k)
                if !valid
                    _ch_flag!(status, 5, p, 1)
                    return nothing
                end
                _cyp_bin_add!(digits, width, j, part)
            end
        end
    end
    return nothing
end

function _ciy_charge_finish!(status, rho, digits, offset, dx, atol, rtol, width)
    j = _ch_index()
    i = j + offset
    @inbounds if j <= width && isnan(rho[i])
        value = _cyp_bin_value(digits, width, j)
        # The bin converter refuses nonzero subnormal and overflowing sums.
        # A normal nearest rounding costs at most half a spacing.
        error = CUDA.mul_rp(abs(value), eps(Float64) / 2)
        _ciy_charge_resolved(value, error, dx, atol, rtol) || _ch_flag!(status, 5, i, 1)
        rho[i] = value
    end
    return nothing
end

# The opening cell's node offsets are -1:2, face offsets -1:1. A trial
# reaching either adjacent chart can therefore touch -2:3 and -2:2.
@inline function _ciy_combine(a, b, forward, u, v)
    opening = (0.0, a..., 0.0)
    closing = forward ? (0.0, 0.0, b...) : (b..., 0.0, 0.0)
    result = map(opening, closing) do x, y
        l, lok = _cye_product(x, u)
        r, rok = _cye_product(y, v)
        total, added = _cye_sum(l, r)
        (total, lok && rok && added)
    end
    return map(first, result), all(last, result)
end

@inline function _ciy_path(crossed, a, b)
    if crossed == 0
        nodes, faces, valid = _dyee_pcs_path_means(a, b, _cye_sum, _cye_product)
        sweep, swept = _cye_sum(b, -a)
        return (0.0, nodes..., 0.0), (0.0, faces..., 0.0), sweep, valid && swept
    end
    left, right = _cye_chart_boundary(_CH.PCS(), crossed)
    s, f, ok1 = _dyee_pcs_path_means(a, left, _cye_sum, _cye_product)
    t, g, ok2 = _dyee_pcs_path_means(right, b, _cye_sum, _cye_product)
    l, r = abs(CUDA.sub_rn(left, a)), abs(CUDA.sub_rn(b, right))
    travel = CUDA.add_rn(l, r)
    u, v = CUDA.div_rn(l, travel), CUDA.div_rn(r, travel)
    valid =
        _ch_supported(travel) &&
        travel > 0 &&
        _ch_supported(u) &&
        _ch_supported(v) &&
        (_ch_zero(l) || !_ch_zero(u)) &&
        (_ch_zero(r) || !_ch_zero(v))
    forward = crossed > 0
    nodes, nok = _ciy_combine(s, t, forward, u, v)
    faces, fok = _ciy_combine(f, g, forward, u, v)
    return nodes, faces, forward ? travel : -travel, valid && ok1 && ok2 && nok && fok
end

# Relativistic runs store proper velocity p/m, as in the compatible
# CPU midpoint scheme. Scale the sum of squares before forming gamma.
# A tiny normalized component contributes below unit roundoff at 1.
@inline function _ciy_gamma(u, c)
    w = map(x -> CUDA.div_rn(x, c), u)
    scale = max(1.0, abs(w[1]), abs(w[2]), abs(w[3]))
    if scale == 1.0
        return sqrt(CUDA.add_rn(1.0, _cye_rel_norm2(w)))
    end
    unit = CUDA.div_rn(1.0, scale)
    normalized = map(x -> CUDA.div_rn(x, scale), w)
    return CUDA.mul_rn(
        scale,
        sqrt(CUDA.add_rn(CUDA.mul_rn(unit, unit), _cye_rel_norm2(normalized))),
    )
end

@inline function _ciy_kinematics(v0, v1, p, ::Nothing)
    @inbounds begin
        u = ntuple(d -> _cie_midpoint(v0[d][p], v1[d][p]), Val(3))
        return u, true, 2.0
    end
end

# The path, transverse current, force and energy use the same discrete
# gradient, (p0 + p1) / (m * (gamma0 + gamma1)). It differs from the
# mean of the physical endpoint velocities even in one dimension.
@inline function _ciy_kinematics(v0, v1, p, c::Float64)
    @inbounds begin
        a = ntuple(d -> v0[d][p], Val(3))
        b = ntuple(d -> v1[d][p], Val(3))
    end
    ga, gb = _ciy_gamma(a, c), _ciy_gamma(b, c)
    g = CUDA.add_rn(ga, gb)
    total, ok = _cye_rel_add(a, b)
    divided = map(x -> _cye_rel_div(x, g), total)
    u = map(first, divided)
    _, _, subluminal = _cye_rel_beta(u, c)
    return u, ok && _ch_supported(g) && all(last, divided) && subluminal, g
end

function _ciy_orbits!(status, data, x1, x0, v0, v1, weights, q, h, L, dx, n, rel, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            v, kinematics = _ciy_kinematics(v0, v1, p, rel)
            wrapped, winding, distance, failure = _cye_drift_endpoint(x0[p], v[1], h, L, dx)
            if !(kinematics && iszero(failure) && all(_ch_supported, v))
                return _ciy_reject_orbit!(status, data, p, 4, 1)
            end
            c0, a, first_ok = _cye_location(_CH.PCS(), x0[p], L, dx, n)
            c1, b, last_ok = _cye_location(_CH.PCS(), wrapped, L, dx, n)
            crossed = c1 + winding * n - c0
            if !(first_ok && last_ok && _cye_crossing(_CH.PCS(), crossed, a, b, distance))
                return _ciy_reject_orbit!(status, data, p, 4, 1)
            end
            nodes, faces, sweep, valid = _ciy_path(crossed, a, b)
            charge, density, loaded = _cye_charge_density(q, weights[p], dx)
            sy, y_ok = _cye_product(h, v[2])
            sz, z_ok = _cye_product(h, v[3])
            ix, ix_ok = _cye_product(charge, sweep)
            iy, iy_ok = _cye_product(density, sy)
            iz, iz_ok = _cye_product(density, sz)
            path, path_ok = _cye_product(dx, sweep)
            if !(valid && loaded && y_ok && z_ok && ix_ok && iy_ok && iz_ok && path_ok)
                return _ciy_reject_orbit!(status, data, p, 5, 2)
            end
            x1[p] = wrapped
            data[p] = (; cell = c0, nodes, faces, load = (ix, iy, iz), path)
        end
    end
    return nothing
end

# Across population launches the midpoint E, midpoint B and candidate E
# arrays are free until the source and its two transverse rows are ready.
# Preserve the original summation order and bound the discarded terms as
# for charge. An unresolved component gets a separate signed-bin retry.
@inline function _ciy_current_start(I, acc, i)
    haskey(acc, :digits) && return nothing
    return ntuple(Val(3)) do d
        @inbounds begin
            acc.first && return (0.0, 0.0, 0.0, 0.0)
            return (I[d][i], acc.tail[d][i], acc.lo[d][i], acc.hi[d][i])
        end
    end
end

@inline function _ciy_current_add(terms, load, f, s, acc, j)
    if haskey(acc, :digits)
        d = acc.component
        atom, resolved = _cye_product(load[d], d == 1 ? f : s)
        resolved && _cyp_bin_add!(acc.digits, acc.width, j, atom)
        return nothing, resolved
    end
    next = map(terms, load, (f, s, s)) do term, value, shape
        main, tail, lo, hi = term
        part, valid = _cye_product(value, shape)
        total, lost = _cx_two_sum(main, part)
        tail, rest = _cx_two_sum(tail, lost)
        lo, hi = CUDA.add_rm(lo, rest), CUDA.add_rp(hi, rest)
        ok = valid && _ch_supported(total) && isfinite(lo) && isfinite(hi)
        ((total, tail, lo, hi), ok)
    end
    return map(first, next), all(last, next)
end

@inline function _ciy_current_store!(status, I, terms, acc, i, n)
    haskey(acc, :digits) && return nothing
    @inbounds for d = 1:3
        main, tail, lo, hi = terms[d]
        if acc.last
            main, ok = _ciy_charge_total(main, tail, lo, hi, 1.0, acc.atol, acc.rtol)
            if !ok
                main = NaN
                CUDA.atomic_max!(pointer(status, 6), i)
                CUDA.atomic_max!(pointer(status, 7), n + 1 - i)
            end
        else
            acc.tail[d][i], acc.lo[d][i], acc.hi[d][i] = tail, lo, hi
        end
        I[d][i] = main
    end
    return nothing
end

function _ciy_impulse!(status, I, data, keys, offsets, acc, width)
    j = _ch_index()
    if j <= width
        i, n = j + acc.offset, length(I[1])
        @inbounds begin
            haskey(acc, :digits) && !isnan(I[acc.component][i]) && return nothing
            terms = _ciy_current_start(I, acc, i)
            for k = 1:6
                bin = _cie_cell(i - 1 + 3 - k, n)
                for row = offsets[bin]:(offsets[bin+1]-1)
                    a = data[_cie_row(keys[row])]
                    f = k <= 5 ? a.faces[k] : 0.0
                    terms, ok = _ciy_current_add(terms, a.load, f, a.nodes[k], acc, j)
                    ok || _ch_flag!(status, 5, i, 3)
                end
            end
            _ciy_current_store!(status, I, terms, acc, i, n)
        end
    end
    return nothing
end

# A small field between two large opposite weighted samples can vanish
# before the Lorentz defect sees it. Include both product and sum errors
# in the bound. Use the original gather when resolved, otherwise correct
# it within the same envelope as a signed deposit.
@inline function _ciy_gather_part(total, field, weight)
    term = _ciy_scale(weight, _ciy_exact(field))
    next = _ciy_compensated_add(total, term)
    valid = _ch_supported(term[1]) && !_CH._deposition_product_lost(field, weight, term[1])
    return next, valid && _ch_supported(next[1])
end

@inline _ciy_gather_total(x, scale, tolerance) =
    _ciy_charge_total(x[1], 0.0, x[2], x[3], scale, 0.0, tolerance)

@inline function _ciy_weighted_gather(field, indices, weights, scale, tolerance)
    total, ok = _ciy_exact(0.0), true
    @inbounds for k = 1:length(weights)
        total, valid = _ciy_gather_part(total, field[indices[k]], weights[k])
        ok &= valid
    end
    value, resolved = _ciy_gather_total(total, scale, tolerance)
    return value, ok && resolved, total
end

@inline function _ciy_gather(E, B, a, n, electric, magnetic, tolerance)
    nodes = ntuple(k -> _cie_cell(a.cell + k - 3, n), Val(6))
    faces = ntuple(k -> nodes[k], Val(5))
    ex, xok, x = _ciy_weighted_gather(E[1], faces, a.faces, electric, tolerance)
    ey, yok, y = _ciy_weighted_gather(E[2], nodes, a.nodes, electric, tolerance)
    ez, zok, z = _ciy_weighted_gather(E[3], nodes, a.nodes, electric, tolerance)
    by, byok, u = _ciy_weighted_gather(B[2], faces, a.faces, magnetic, tolerance)
    bz, bzok, w = _ciy_weighted_gather(B[3], faces, a.faces, magnetic, tolerance)
    @inbounds bx = B[1][nodes[3]]
    valid = xok && yok && zok && byok && bzok
    return (ex, ey, ez), (bx, by, bz), valid, (x, y, z), (_ciy_exact(bx), u, w)
end

# The represented midpoint can lose half a spacing when the endpoints
# differ by an odd number of spacings. Enclose the force from the actual
# endpoints too, after the rounded gather passes its own checks.
@inline _ciy_offsets(a, n) = -2:3
@inline function _ciy_orbit_weights(a, j, n)
    k = j + 3
    @inbounds return a.nodes[k], k <= 5 ? a.faces[k] : 0.0
end

@inline function _ciy_endpoint_sample(total, initial, final, i, weight)
    @inbounds value = _ciy_mean(initial[i], final[i])
    return _ciy_compensated_add(total, _ciy_scale(weight, value))
end

@inline function _ciy_endpoint_gather(E0, B0, E1, B1, a, n)
    ex = ey = ez = by = bz = _ciy_exact(0.0)
    @inbounds bx = _ciy_exact(B0[1][_cie_cell(a.cell, n)])
    for j in _ciy_offsets(a, n)
        i = _cie_cell(a.cell + j, n)
        s, f = _ciy_orbit_weights(a, j, n)
        ex = _ciy_endpoint_sample(ex, E0[1], E1[1], i, f)
        ey = _ciy_endpoint_sample(ey, E0[2], E1[2], i, s)
        ez = _ciy_endpoint_sample(ez, E0[3], E1[3], i, s)
        by = _ciy_endpoint_sample(by, B0[2], B1[2], i, f)
        bz = _ciy_endpoint_sample(bz, B0[3], B1[3], i, f)
    end
    return (ex, ey, ez), (bx, by, bz)
end

@inline function _ciy_add_product(a, b, c)
    term, multiplied = _cye_product(b, c)
    value, added = _cye_sum(a, term)
    return value, multiplied && added
end

# Freeze the orbit, B and gamma sum g. With a = 1 + 2 response / g
# and t = kick B / g, solve a delta - delta x t = -defect. Rescale
# both coefficients before taking any squares. This is only a predictor.
# The actual Maxwell and Lorentz residuals never use the approximation.
@inline function _ciy_response_step(defect, b, kick, g, response)
    a = CUDA.add_rn(1.0, CUDA.mul_rn(response, CUDA.div_rn(2.0, g)))
    rotation = CUDA.div_rn(kick, g)
    # When |kick/g| exceeds one, divide both sides by its magnitude
    # before forming the cross product. Even a finite field and kick
    # can have a product larger than Float64.
    diagonal, t = if abs(rotation) > 1.0
        CUDA.div_rn(a, abs(rotation)), signbit(rotation) ? map(-, b) : b
    else
        a, map(x -> CUDA.mul_rn(rotation, x), b)
    end
    scale = max(diagonal, abs(t[1]), abs(t[2]), abs(t[3]))
    l = CUDA.div_rn(diagonal, scale)
    u = map(x -> CUDA.div_rn(x, scale), t)
    r = map(x -> CUDA.div_rn(-x, a), defect)
    l2 = CUDA.mul_rn(l, l)
    denom = CUDA.add_rn(l2, _cye_rel_norm2(u))
    dot = CUDA.add_rn(
        CUDA.mul_rn(u[1], r[1]),
        CUDA.add_rn(CUDA.mul_rn(u[2], r[2]), CUDA.mul_rn(u[3], r[3])),
    )
    return ntuple(Val(3)) do i
        j, k = _cye_next(i, 3), _cye_previous(i, 3)
        cross = CUDA.sub_rn(CUDA.mul_rn(r[j], u[k]), CUDA.mul_rn(r[k], u[j]))
        num = CUDA.add_rn(
            CUDA.mul_rn(u[i], dot),
            CUDA.add_rn(CUDA.mul_rn(l2, r[i]), CUDA.mul_rn(l, cross)),
        )
        CUDA.div_rn(num, denom)
    end
end

function _ciy_force!(
    status,
    prediction,
    work,
    data,
    v0,
    v1,
    weights,
    E,
    B,
    E0,
    B0,
    E1,
    B1,
    q,
    m,
    kick,
    h,
    n,
    rel,
    response,
    tolerance,
    count,
)
    p = _ch_index()
    if p <= count
        @inbounds begin
            a = data[p]
            v, kinematics, g = _ciy_kinematics(v0, v1, p, rel)
            # A large kick or a fast marker amplifies even a small
            # absolute gather error in a nearly cancelled field.
            speed = max(abs(v[1]), abs(v[2]), abs(v[3]))
            electric_scale = max(1.0, abs(kick))
            magnetic_scale = clamp(CUDA.mul_rp(abs(kick), speed), 1.0, floatmax(Float64))
            e, b, gathered, eb, bb =
                _ciy_gather(E, B, a, n, electric_scale, magnetic_scale, tolerance)
            defects = (0.0, 0.0, 0.0)
            charge, loaded = _cye_product(q, weights[p])
            mass, weighted = _cye_product(m, weights[p])
            valid = kinematics && gathered && loaded && weighted
            norm, kinetic, particle, path = 0.0, 0.0, 0.0, 0.0
            for d = 1:3
                j, k = _cye_next(d, 3), _cye_previous(d, 3)
                l, lok = _cye_product(v[j], b[k])
                r, rok = _cye_product(v[k], b[j])
                rotation, rotok = _cye_sum(l, -r)
                force, fok = _cye_sum(e[d], rotation)
                change, cok = _cye_product(kick, force)
                dv, dok = _cye_sum(v1[d][p], -v0[d][p])
                defect, ok = _cye_sum(dv, -change)
                valid &= lok && rok && rotok && fok && cok && dok && ok
                norm = max(norm, CUDA.div_rn(abs(defect), max(1.0, abs(v0[d][p]))))
                if response === nothing
                    predicted, pok = _cye_sum(v0[d][p], change)
                    prediction[d][p] = predicted
                    valid &= pok
                else
                    defects = Base.setindex(defects, defect, d)
                end

                momentum, mok = _cye_product(mass, dv)
                kinetic, kok = _ciy_add_product(kinetic, momentum, v[d])
                electric, eok = _cye_product(charge, e[d])
                distance, distok = _cye_product(h, v[d])
                particle, wok = _ciy_add_product(particle, electric, distance)
                path, pathok = _ciy_add_product(path, electric, d == 1 ? a.path : distance)
                valid &= mok && kok && eok && distok && wok && pathok
            end
            if response !== nothing
                update = _ciy_response_step(defects, b, kick, g, response)
                for d = 1:3
                    predicted, pok = _cye_sum(v1[d][p], update[d])
                    prediction[d][p] = predicted
                    valid &= pok
                end
            end
            if !valid
                _ch_flag!(status, 5, p, 4)
                return nothing
            end
            # A row already above tolerance cannot end this solve. The
            # other rows need independent cancellation-aware acceptance.
            if norm <= tolerance
                bound = _ciy_lorentz_bound(v0, v1, p, v, e, b, kick, rel)
                if bound <= tolerance
                    bound = _ciy_lorentz_bound(v0, v1, p, v, eb, bb, kick, rel)
                end
                if bound <= tolerance
                    ee, be = _ciy_endpoint_gather(E0, B0, E1, B1, a, n)
                    bound = _ciy_lorentz_bound(v0, v1, p, v, ee, be, kick, rel)
                end
                bound <= tolerance || _ciy_maximum!(status, 5, bound)
            end
            _ciy_maximum!(status, 4, norm)
            work[1][p], work[2][p], work[3][p] = kinetic, particle, path
        end
    end
    return nothing
end

# Remove B from the two transverse midpoint equations. The positive
# Helmholtz inverse is diagonal in the periodic Fourier basis.
function _ciy_rhs!(status, out, E, B, I, half_electric, n)
    i = _ch_index()
    if i <= n
        # A pending signed-bin retry regenerates both rows before cuFFT.
        @inbounds (isnan(I[2][i]) || isnan(I[3][i])) && return nothing
        j = _cye_previous(i, n)
        @inbounds for d = 2:3
            other = 5 - d
            factor = d == 2 ? -half_electric : half_electric
            curl, cok = _cye_curl_increment(B[other][i], B[other][j], factor)
            vacuum, vok = _cye_sum(E[d][i], curl)
            value, ok = _ciy_add_product(vacuum, -0.5, I[d][i])
            cok && vok && ok || _ch_flag!(status, 5, i, 5)
            _ciy_maximum!(status, d + 2, value)
            out[d][i] = value
        end
    end
    return nothing
end

function _ciy_filter!(status, out, modes, inverse, courant, n)
    i = _ch_index()
    if i <= n
        @inbounds begin
            a, b = modes[i], inverse[i]
            # In variable mode the permanent table holds the grid symbol.
            # Rebuild the multiplier in place without uploading a new array.
            if courant !== nothing
                b = inv(1.0 + abs2(courant * b))
            end
            re, rok = _cye_product(real(a), b)
            im, iok = _cye_product(imag(a), b)
            rok && iok || _ch_flag!(status, 8, i, 4)
            out[i] = ComplexF64(re, im)
        end
    end
    return nothing
end

function _ciy_midpoint!(status, out, opening, closing, n)
    i = _ch_index()
    if i <= n
        @inbounds for d = 1:3
            value = _cie_midpoint(opening[d][i], closing[d][i])
            _ch_supported(value) || _ch_flag!(status, 5, i, 6)
            out[d][i] = value
        end
    end
    return nothing
end

# Re-evaluate each equation on the actual endpoints, including the full
# longitudinal Ampere row. The intermediate Fourier solution is not a witness.
function _ciy_maxwell!(
    status,
    work,
    E0,
    B0,
    E1,
    B1,
    E,
    B,
    I,
    electric,
    magnetic,
    c2,
    dx,
    tolerance,
    n,
)
    i = _ch_index()
    if i <= n
        j, k = _cye_previous(i, n), _cye_next(i, n)
        er, br, grid, field = 0.0, 0.0, 0.0, 0.0
        @inbounds for d = 1:3
            de, eok = _cye_sum(E1[d][i], -E0[d][i])
            db, bok = _cye_sum(B1[d][i], -B0[d][i])
            ce, cb = 0.0, 0.0
            if d != 1
                other = 5 - d
                ce, ceok =
                    _cye_curl_increment(B[other][i], B[other][j], d == 2 ? -electric : electric)
                cb, cbok =
                    _cye_curl_increment(E[other][k], E[other][i], d == 2 ? magnetic : -magnetic)
                ceok && cbok || _ch_flag!(status, 5, i, 7)
            end
            vacuum, vok = _cye_sum(de, -ce)
            ampere, aok = _cye_sum(vacuum, I[d][i])
            faraday, fok = _cye_sum(db, -cb)
            er = max(er, CUDA.div_rn(abs(ampere), max(1.0, abs(E0[d][i]))))
            br = max(br, CUDA.div_rn(abs(faraday), max(1.0, abs(B0[d][i]))))
            bound = _ciy_maxwell_bound(E0, B0, E1, B1, I, d, i, j, k, electric, magnetic)
            bound <= tolerance || _ch_flag!(status, 6, i, d)
            e, dxok = _cye_product(dx, E[d][i])
            b, dbok = _cye_product(dx, B[d][i])
            b, c2ok = _cye_product(c2, b)
            grid, gok = _ciy_add_product(grid, e, I[d][i])
            field, weok = _ciy_add_product(field, e, de)
            field, wbok = _ciy_add_product(field, b, db)
            if !(eok && bok && vok && aok && fok && dxok && dbok && c2ok && gok && weok && wbok)
                _ch_flag!(status, 5, i, 8)
                return nothing
            end
        end
        @inbounds begin
            _ciy_maximum!(status, 4, er)
            _ciy_maximum!(status, 5, br)
            work[1][i], work[2][i] = grid, field
        end
    end
    return nothing
end
