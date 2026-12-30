# Fourier elimination of the integer-time Maxwell block for a trial
# midpoint current. The discrete derivative is nonsingular away from
# the mean on the odd meshes used here. Each batch is column-major,
# one full complex spectrum per component, on the caller's CUDA stream.
function _cpem_spectral_workspace(n, T)
    prod(big.(n)) <= fld(_CH_INDEX_LIMIT, 15) ||
        throw(ArgumentError("implicit electromagnetic FFT batch exceeds the CUDA index limit"))
    # Widen before taking differences of two single-precision states.
    # The accepted fields and the gathers retain the grid precision.
    input = _cx_array(ComplexF64, (n..., 15))
    output = _cx_array(ComplexF64, (n..., 9))
    axes = ntuple(identity, length(n))
    forward = CUDA.cuFFT.plan_fft!(input, axes)
    inverse = CUDA.cuFFT.plan_bfft!(output, axes)
    mid = (; E = _cx_vectors(T, n), B = _cx_vectors(T, n))
    varied = _CHStatus(undef, 1)
    dc = _CHStatus(undef, 9 * _CYP_BINS)
    return (; input, output, forward, inverse, mid, varied, dc)
end

function _cpem_field_storage(T, n)
    return (;
        E = _cx_vectors(T, n),
        B = _cx_vectors(T, n),
        J = _cx_vectors(T, n),
        Jraw = _cx_vectors(T, n),
        rho = _cx_array(T, n),
    )
end

# Subtract the reference midpoint before rounding either mean. Half a
# spacing can otherwise disappear in a strong field.
@inline function _cpem_midpoint_delta(fields, d, i, j)
    @inbounds begin
        a, r = _cx_two_sum(Float64(fields[d][i]), Float64(fields[d+6][i]))
        b, t = _cx_two_sum(Float64(fields[d][j]), Float64(fields[d+6][j]))
    end
    z, e = _cx_two_sum(a, -b)
    return CUDA.add_rn(z, CUDA.add_rn(e, CUDA.sub_rn(r, t))) / 2
end

# Subtract the two stored densities at the node. In Fourier space a
# small change can disappear behind an unrelated static charge, even
# with complex binary64 transforms. The solve passes eleven fields.
# Lanes ten and eleven hold the rounded increment and the endpoint.
# Lane thirteen carries the subtraction remainder in the same FFT.
@inline function _cpem_input(fields::NTuple{N}, d, i, legacy) where {N}
    @inbounds x = Float64(fields[d][i])
    if N == 11 && d == 10
        @inbounds y = Float64(fields[11][i])
        return CUDA.sub_rn(y, x)
    elseif N == 15 && d <= 6 && !legacy
        return _cpem_midpoint_delta(fields, d, i, 1)
    end
    return x
end

@inline function _cpem_change_tail(fields, i)
    @inbounds a, b = Float64(fields[10][i]), Float64(fields[11][i])
    return last(_cx_two_sum(b, -a))
end

# The divergence differentiates component d only along its own axis.
# A different offset on each parallel grid line has zero derivative,
# even if it varies strongly in the transverse directions.
@inline function _cpem_line_level(fields, d, origin::NTuple{D}) where {D}
    axis = (d - 1) % 3 + 1
    @inbounds return Float64(fields[d][axis <= D ? origin[axis] : 1])
end

# Each line has one veto bit per component at its first node. A pulse
# on a weak line must not prevent removing an unrelated strong offset.
# A second kernel sees all the votes before shifting any of that line.
function _cpem_center_lines!(status, input, fields, lines, current, count)
    i = _ch_index()
    if i <= count
        field = first(fields)
        idx = CartesianIndices(size(field))[i]
        @inbounds for d = 1:(current ? 9 : 6)
            axis = (d - 1) % 3 + 1
            axis <= ndims(field) || continue
            origin = i - (idx[axis] - 1) * stride(field, axis)
            iszero(lines[origin] & (Int64(1) << (d - 1))) || continue
            lane = d <= 6 ? d : d + 6
            slot = i + (lane - 1) * count
            level = Float64(fields[lane][origin])
            input[slot] = complex(CUDA.sub_rn(real(input[slot]), level))
        end
    end
    return nothing
end

# Every input in a batch has the same element type and shape.
# The upper bound leaves room for the unnormalized forward and
# backward transforms, multiplication by c² and the mode operators.
function _cpem_pack!(
    status,
    input,
    varied,
    dc,
    fields::NTuple{N},
    legacy,
    initial,
    previous,
    lines,
    count,
) where {N}
    i = _ch_index()
    if i <= count
        field = first(fields)
        idx = CartesianIndices(size(field))[i]
        origin = ntuple(a -> i - (idx[a] - 1) * stride(field, a), Val(ndims(field)))
        changes = Int64(0)
        @inbounds for d = 1:15
            if N == 11 && d == 13
                # A small orthogonal charge can disappear even in a
                # nodal subtraction. Its rate after division by h need
                # not be small. The endpoint checks bound both inputs.
                tail = _cpem_change_tail(fields, i)
                isfinite(tail) || _ch_flag!(status, 8, i, d)
                input[i+12count] = complex(isfinite(tail) ? tail : 0.0)
                continue
            end
            x = d <= N ? _cpem_input(fields, d, i, legacy) : 0.0
            if N == 11 && d == 10
                rho = Float64(fields[10][i])
                _ch_supported(rho) && abs(rho) <= 0x1p400 || _ch_flag!(status, 8, i, d)
            end
            if !_ch_supported(x) || abs(x) > 0x1p400
                _ch_flag!(status, 8, i, d)
                x = 0.0
            end
            # A longitudinal projection can remove every nonzero mode.
            # Accumulate the signed DC inputs before any FFT rounding.
            if dc !== nothing && d <= 9
                _cyp_bin_add!(dc, 9, d, x)
            end
            if d <= N
                for a in eachindex(origin)
                    y = _cpem_input(fields, d, origin[a], legacy)
                    if x != y
                        changes |= Int64(1) << (3 * (d - 1) + a - 1)
                    end
                    # One global reference can hide a transverse derivative.
                    # Compare both endpoints even when the shifted samples
                    # are identical. Bits 45:53 belong to the divergences.
                    if N == 15 &&
                       !legacy &&
                       length(origin) > 1 &&
                       d <= 6 &&
                       a != (d - 1) % 3 + 1 &&
                       i != origin[a] &&
                       x == y &&
                       (
                           fields[d][i] != fields[d][origin[a]] ||
                           fields[d+6][i] != fields[d+6][origin[a]]
                       )
                        changes |= Int64(1) << 54
                    end
                    # The rounded increment alone cannot prove that the
                    # charge change is independent of this axis. Keep the
                    # opening density and the subtraction tail separately.
                    if N == 11 && d == 10
                        j = origin[a]
                        if fields[10][i] != fields[10][j]
                            changes |= Int64(1) << (33 + a - 1)
                        end
                        if _cpem_change_tail(fields, i) != _cpem_change_tail(fields, j)
                            changes |= Int64(1) << (36 + a - 1)
                        end
                    end
                end
            end
            if N == 15 && previous !== nothing && d >= 13 && lines === nothing
                # The first transform verified the same per-line shift
                # for all current samples. The integrated residual still
                # uses the original duration and both endpoint densities.
                if iszero(previous[1] & (Int64(1) << (44 + d - 6)))
                    x = CUDA.sub_rn(x, _cpem_line_level(fields, d, origin))
                end
            elseif N == 15 && (initial ? d <= 6 || (previous !== nothing && d >= 13) : d >= 7)
                # At zero duration the six curl lanes duplicate the
                # endpoint. Use them for a second derivative input. A
                # large transverse offset can bury a resolved Gauss defect.
                level = _cpem_line_level(fields, d, origin)
                delta = CUDA.sub_rn(x, level)
                # Keep the old close-to-origin cases too. If both samples
                # are within sqrt(eps) of a common nonzero level, their ratio
                # is in [1/2,2] and their difference is exact.
                anchor = Float64(fields[d][1])
                near = sqrt(eps(Float64))
                close =
                    abs(delta) <= near * abs(level) ||
                    max(abs(x - anchor), abs(level - anchor)) <= near * abs(anchor)
                axis = (d - 1) % 3 + 1
                component = d <= 6 ? d : d - 6
                if lines !== nothing
                    if !close && axis <= length(origin)
                        CUDA.atomic_or!(pointer(lines, origin[axis]), Int64(1) << (component - 1))
                    end
                elseif close
                    initial && (x = delta)
                    # Bits 55:63 flag a possible nonzero shift on any
                    # parallel line. The second pass verifies its full extent.
                    if length(origin) > 1 &&
                       axis <= length(origin) &&
                       i != origin[axis] &&
                       !iszero(level)
                        changes |= Int64(1) << (54 + component)
                    end
                else
                    # The one-dimensional case needs only this veto.
                    changes |= Int64(1) << (44 + component)
                end
            end
            input[i+(d-1)*count] = complex(x)
        end
        iszero(changes) || CUDA.atomic_or!(pointer(varied), changes)
    end
    return nothing
end

# Divide the signed integer sum before rounding to binary64. Even a
# representable mean can disappear if count times that mean is rounded
# first. Only the DC lane reads these bins after the forward transform.
@inline function _cpem_mean!(bins, slot, count)
    carry = Int64(0)
    @inbounds for k = 0:(_CYP_BINS-1)
        carry = (carry + bins[slot+9k]) >> _CYP_DIGIT
    end
    sign = carry < 0 ? Int64(-1) : Int64(1)
    carry = Int64(0)
    first, last = _CYP_BINS, -1
    @inbounds for k = 0:(_CYP_BINS-1)
        raw = carry + sign * bins[slot+9k]
        carry = raw >> _CYP_DIGIT
        digit = raw & Int64(_CYP_MASK)
        bins[slot+9k] = digit
        if !iszero(digit)
            first = min(first, k)
            last = k
        end
    end
    last < 0 && return 0.0
    # Keep the original restriction on a nonzero subnormal sum.
    @inbounds (last < 2 || (last == 2 && bins[slot+18] < 16)) && return NaN

    # The remainder is smaller than the signed 32-bit grid count.
    # A 24-bit digit therefore fits beside it in an Int64. Retain 53
    # significant quotient bits. All lower digits contribute to ties.
    q = r = Int64(0)
    signbits = sign < 0 ? UInt64(1) << 63 : UInt64(0)
    @inbounds for k = last:-1:0
        digit, r = divrem((r << _CYP_DIGIT) + bins[slot+9k], count)
        if q < (Int64(1) << 29)
            q = (q << _CYP_DIGIT) | digit
        else
            cut = 64 - leading_zeros(q) - 29
            q = (q << (_CYP_DIGIT - cut)) | (digit >> cut)
            half = Int64(1) << (cut - 1)
            sticky = k > first || !iszero(r) || !iszero(digit & (half - 1))
            q += !iszero(digit & half) && (sticky || isodd(q))
            # The leading quotient bit supplies the exponent bias. An
            # upward carry advances it automatically. Inputs are bounded
            # by 2^400, so the mean cannot exceed binary64 range.
            bits = (UInt64(k * _CYP_DIGIT + cut) << 52) + UInt64(q)
            return reinterpret(Float64, signbits | bits)
        end
    end
    # The quotient ran to the least binary64 quantum before filling the
    # significand. Round the remaining fraction of that quantum directly.
    q += 2r > count || (2r == count && isodd(q))
    return reinterpret(Float64, signbits | UInt64(q))
end

# If no line varies along an axis, every nonzero frequency along that
# axis has zero amplitude. Odd-length FFTs can leak a constant into
# other modes. Reimpose only these exact symmetries, even for Float32
# inputs. Keep every mode on an axis with any observed variation.
function _cpem_constants!(
    status,
    input,
    varied,
    dc,
    fields::NTuple{N},
    legacy,
    old,
    initial,
    count,
) where {N}
    i = _ch_index()
    if i <= count
        idx = CartesianIndices(size(first(fields)))[i]
        modes = Int64(0)
        for a = 1:ndims(first(fields))
            idx[a] != 1 && (modes |= Int64(1) << (a - 1))
        end
        @inbounds changes = varied[1]
        # The subtraction remainder has its own axis mask. Its DC
        # value is immaterial because continuity leaves the mean free.
        if N == 11 && !iszero(modes & ~(changes >> 36))
            @inbounds input[i+12count] = complex(0.0)
        end
        @inbounds for d = 1:N
            axes = (changes >> (3 * (d - 1))) & Int64(7)
            if dc !== nothing && d <= 9 && i == 1
                flat = iszero(axes)
                x = flat ? _cpem_input(fields, d, 1, legacy) : 0.0
                if old === nothing
                    value = flat ? x : _cpem_mean!(dc, d, count)
                else
                    # Preserve the original transforms for files from both
                    # fixed schemes. Reject a historical current if rounding
                    # the sum first loses a resolved integrated mean.
                    total = flat ? x * count : _cyp_bin_value(dc, 9, d)
                    value = legacy ? total : (flat ? x : total / count)
                    if d > 6
                        expected = flat ? x : _cpem_mean!(dc, d, count)
                        actual = legacy ? total / count : value
                        error = _ciy_scale(old.h, _cpem_delta(actual, expected))
                        # Only a provisional fixed point tests Ampère.
                        # Valid historical reports remain bitwise unchanged.
                        bound = _ciy_abs_bound(error)
                        bound <= old.atol || _cpem_max!(status, 5, bound, i)
                    end
                end
                input[1+(d-1)*count] = complex(value)
            elseif !iszero(modes & ~axes)
                input[i+(d-1)*count] = complex(0.0)
            elseif iszero(axes)
                input[i+(d-1)*count] = complex(_cpem_input(fields, d, 1, legacy) * count)
            end
        end
        if N == 15 && initial
            # Use the offset-free spectrum only when every subtraction
            # was exact. Both copies have the same zero-mode derivative.
            @inbounds for d = 1:6
                iszero(changes & (Int64(1) << (44 + d))) || continue
                input[i+(d+5)*count] = input[i+(d-1)*count]
            end
        elseif N == 15 && i == 1
            # A successful status has no error component. A later kernel
            # error overwrites this request together with its category.
            @inbounds if !legacy && iszero(status[1])
                lines = !iszero(changes & (Int64(1) << 54))
                # A strong level on any other line can also contaminate
                # the transform without changing the first sample. Check
                # fields varying along two or more axes in the same way.
                for d = 0:5
                    bits = (changes >> (3d)) & Int64(7)
                    lines |= !iszero(bits & (bits - 1))
                end
                lines && (status[3] = -1)
            end
            # Recheck a component varying along its divergence axis
            # if even one line may admit a shift. The velocity maximum
            # is complete, so its sign bit shares the existing status read.
            @inbounds for d = 1:9
                veto = !iszero(changes & (Int64(1) << (44 + d)))
                veto && iszero(changes & (Int64(1) << (54 + d))) && continue
                axis = (d - 1) % 3
                own = 3 * (d + 5) + axis
                if !iszero(changes & (Int64(1) << own))
                    status[4] |= typemin(Int64)
                    break
                end
            end
        end
    end
    return nothing
end

@inline _cpem_i(z) = complex(-imag(z), real(z))
@inline _cpem_dot(k, a) = k[1] * a[1] + k[2] * a[2] + k[3] * a[3]
@inline function _cpem_curl(k, a)
    return (
        _cpem_i(k[2] * a[3] - k[3] * a[2]),
        _cpem_i(k[3] * a[1] - k[1] * a[3]),
        _cpem_i(k[1] * a[2] - k[2] * a[1]),
    )
end
@inline function _cpem_wave(k::NTuple{D}, i) where {D}
    idx = CartesianIndices(map(length, k))[i]
    return ntuple(Val(3)) do a
        @inbounds a <= D ? Float64(k[a][idx[a]]) : 0.0
    end
end
@inline function _cpem_vector(input, i, stride, start)
    ntuple(Val(3)) do d
        @inbounds input[i+(start+d-1)*stride]
    end
end

# On an axial mode the parallel component has no transverse part.
# Avoid leaving a residual from a multiply followed by its reciprocal.
@inline function _cpem_perp(a, k, parallel, d)
    aligned = iszero(k[mod1(d + 1, 3)]) && iszero(k[mod1(d + 2, 3)])
    return aligned ? zero(a[d]) : a[d] - k[d] * parallel
end

# Each octal digit holds the variation flags for one component.
# The longitudinal contribution k_d k_m A_m can be nonzero only
# if A_m varies along both d and m. Align the three diagonal flags
# with the first bit of each digit before testing the intersection.
@inline function _cpem_transverse(bits, d)
    along = (bits >> (d - 1)) & Int64(0o111)
    diagonal = (bits & 1) | ((bits >> 1) & Int64(0o10)) | ((bits >> 2) & Int64(0o100))
    return iszero(along & diagonal)
end
@inline function _cpem_raw_axis(bits, d)
    change = (bits >> (27 + d - 1)) & Int64(0o1001)
    return iszero(change) && _cpem_transverse(bits >> 18, d)
end
@inline function _cpem_local_electric(bits, d)
    density = (bits >> (30 + d - 1)) & Int64(0o11)
    return iszero(density) && _cpem_transverse(bits, d)
end

# A stiff mode can nearly cancel the entire local impulse. Keep its
# original transform unless both (1-a)/(1+a) and 1/(1+a) are at
# least one half for every active wave vector. On these odd grids
# the last positive frequency has the largest magnitude on its axis.
@inline function _cpem_local_update(bits, wave, h, c2)
    k2 = 0.0
    @inbounds for d in eachindex(wave)
        # A transverse wave still enters the stiffness bound.
        if !iszero((bits >> (d - 1)) & Int64(0o111111111111))
            k = wave[d]
            k2 += Float64(k[length(k)÷2+1])^2
        end
    end
    return 3 * h * h * c2 * k2 <= 4
end

# With C = i k×, C² is |k|² times the transverse projection.
# J_parallel = i k Δρ/(h |k|²). The longitudinal electric field at
# the endpoint follows from the new charge. The zero mode instead
# evolves with the raw mean current, preserving uniform plasma waves.
@inline function _cpem_mode(k, E, B, J, change, r1, h, c2, legacy, direct)
    k2 = _cpem_dot(k, k)
    if iszero(k2)
        legacy && return (ntuple(d -> E[d] - h * J[d], Val(3)), B, J)
        e = ntuple(d -> complex(CUDA.fma_rn(-h, real(J[d]), real(E[d]))), Val(3))
        # A transverse current is copied from the grid. Its spare DC
        # slot retains the electric mean before the local impulse.
        j = ntuple(d -> _cpem_raw_axis(direct, d) ? E[d] : J[d], Val(3))
        return e, B, j
    end
    invk = inv(k2)
    el = _cpem_dot(k, E) * invk
    bl = _cpem_dot(k, B) * invk
    jl = _cpem_dot(k, J) * invk
    ec = -_cpem_i(r1) * invk
    jc = iszero(h) ? zero(jl) : _cpem_i(change) * (invk / h)
    ce, cb, cj = _cpem_curl(k, E), _cpem_curl(k, B), _cpem_curl(k, J)
    a = h * h * c2 * k2 / 4
    gain = inv(1 + a)
    keep = (1 - a) * gain
    e = ntuple(Val(3)) do d
        keep * _cpem_perp(E, k, el, d) + (h * gain) * (c2 * cb[d] - _cpem_perp(J, k, jl, d)) + k[d] * ec
    end
    b = ntuple(Val(3)) do d
        keep * _cpem_perp(B, k, bl, d) - (h * gain) * (ce[d] - (h / 2) * cj[d])
    end
    j = ntuple(Val(3)) do d
        # No inverse transform of J is needed on a transverse axis.
        # Reuse that lane for the response before subtracting h J.
        # The original E transform remains available for stiff modes.
        if _cpem_raw_axis(direct, d)
            if _cpem_local_electric(direct, d)
                return gain * (h * c2 * cb[d] + a * (h * J[d] - 2 * E[d]))
            end
            # A stationary charge can still require an E projection.
            return keep * _cpem_perp(E, k, el, d) +
                   gain * (h * c2 * cb[d] + a * h * J[d]) +
                   k[d] * ec
        end
        _cpem_perp(J, k, jl, d) + k[d] * jc
    end
    return e, b, j
end

function _cpem_solve_modes!(status, output, input, wave, h, c2, legacy, varied, count)
    i = _ch_index()
    if i <= count
        k = _cpem_wave(wave, i)
        E = _cpem_vector(input, i, count, 0)
        B = _cpem_vector(input, i, count, 3)
        J = _cpem_vector(input, i, count, 6)
        @inbounds begin
            change, r1 = input[i+9count], input[i+10count]
            direct = varied === nothing ? Int64(-1) : varied[1]
            # Historical fixed schemas replay the rounded increment.
            varied === nothing || (change += input[i+12count])
            e, b, j = _cpem_mode(k, E, B, J, change, r1, h, c2, legacy, direct)
            # Save the solved means in the consumed input slots and
            # transform only the fluctuations back to physical space.
            values = (e..., b..., j...)
            for d = 1:9
                slot = i + (d - 1) * count
                if !legacy && i == 1
                    input[slot] = values[d]
                    output[slot] = complex(0.0)
                else
                    output[slot] = values[d]
                end
            end
        end
    end
    return nothing
end

@inline function _cpem_store(status, x, T, i, d, retry = false)
    v = T(x)
    if !_ch_supported(v) || (!iszero(x) && iszero(v))
        # Only underflow of an unpacked field can request another vacuum
        # proposal. Overflows, currents and every certificate remain fatal.
        if retry && abs(x) < floatmin(T)
            # In an empty vacuum the velocity slot is idle until the
            # predictor status read. Keep fatal errors in their own slot.
            CUDA.atomic_or!(pointer(status, 4), Int64(1))
        else
            _ch_flag!(status, 8, i, d)
        end
        return zero(T)
    end
    return v
end

function _cpem_unpack!(status, fields, mid, opening, output, means, raw, varied, solve, count)
    i = _ch_index()
    if i <= count
        T = eltype(fields[1])
        (; wave, h, c2, old) = solve
        @inbounds changes = varied[1]
        local_update = old === nothing && _cpem_local_update(changes, wave, h, c2)
        @inbounds for d = 1:9
            a = output[i+(d-1)*count]
            isfinite(a) || _ch_flag!(status, 8, i, d)
            x = real(a) / count
            means === nothing || (x += real(means[1+(d-1)*count]))
            if local_update && d <= 3 && _cpem_raw_axis(changes, d)
                # Keep the local stream out of an FFT round trip.
                response = real(output[i+(d+5)*count]) / count
                if _cpem_local_electric(changes, d)
                    local_field = CUDA.fma_rn(-h, Float64(raw[d][i]), Float64(opening[d][i]))
                    x = local_field + response
                elseif !iszero(h)
                    projected = response + real(means[1+(d+5)*count])
                    x = CUDA.fma_rn(-h, Float64(raw[d][i]), projected)
                end
            end
            # At initialization the longitudinal projection is the
            # identity on a transverse magnetic component. Preserve
            # the actual seed even below one spacing of its DC mean.
            if iszero(h) && 4 <= d <= 6 && _cpem_transverse(changes >> 9, d - 3)
                x = Float64(opening[d][i])
            end
            if d > 6 && _cpem_raw_axis(changes, d - 6)
                exact = Float64(raw[d-6][i])
                if old === nothing
                    x = exact
                else
                    # Keep historical values and reports, subject to the
                    # same integrated-current gate as the old DC rule.
                    error = _ciy_scale(h, _cpem_delta(T(x), exact))
                    bound = _ciy_abs_bound(error)
                    bound <= old.atol || _cpem_max!(status, 5, bound, i)
                end
            end
            v = _cpem_store(status, x, T, i, d, solve.retry && d <= 6)
            fields[d][i] = v
            if d <= 6
                m = (Float64(opening[d][i]) + Float64(v)) / 2
                mid[d][i] = _cpem_store(status, m, T, i, d + 9, solve.retry)
            end
        end
    end
    return nothing
end

# Each curl contains two different derivatives. Give each its own lane
# and subtract the first midpoint along its differentiation axis. The
# two shifts can vary independently across the other grid directions.
function _cpem_curl_inputs!(status, input, fields, count)
    i = _ch_index()
    if i <= count
        field = first(fields)
        idx = CartesianIndices(size(field))[i]
        origin = ntuple(a -> i - (idx[a] - 1) * stride(field, a), Val(ndims(field)))
        @inbounds for d = 1:6
            axis = (d - 1) % 3 + 1
            j, k = _cye_next(axis, 3), _cye_previous(axis, 3)
            # The residual reads curl B first, then curl E.
            off = d <= 3 ? 3 : 0
            a = j <= length(origin) ? _cpem_midpoint_delta(fields, off + k, i, origin[j]) : 0.0
            b = k <= length(origin) ? _cpem_midpoint_delta(fields, off + j, i, origin[k]) : 0.0
            _ch_supported(a) && _ch_supported(b) || _ch_flag!(status, 8, i, d)
            input[i+(d-1)*count] = complex(a)
            input[i+(d+5)*count] = complex(b)
        end
        @inbounds for d = 13:15
            input[i+(d-1)*count] = complex(0.0)
        end
    end
    return nothing
end

# Evaluate Maxwell and continuity independently of the elimination.
# Form the curls from a fresh transform of the stored endpoints.
# The particles also check the rounded midpoint used by the predictor.
function _cpem_derivatives!(status, output, input, wave, ::Val{Lines}, digits, count) where {Lines}
    i = _ch_index()
    if i <= count
        # Both work kernels finished on this stream. On success the index
        # word is idle. No error can be raised by this kernel, and a later
        # failure writes its own index after all mask updates finish.
        if digits !== nothing && i <= length(digits) && iszero(@inbounds(status[1]))
            mask = Int64(0)
            @inbounds for j = i:count:length(digits)
                iszero(digits[j]) || (mask |= Int64(1) << ((j - 1) ÷ 10))
            end
            iszero(mask) || CUDA.atomic_or!(pointer(status, 2), mask)
        end
        k = _cpem_wave(wave, i)
        if Lines
            @inbounds for d = 1:6
                axis = (d - 1) % 3 + 1
                j, m = _cye_next(axis, 3), _cye_previous(axis, 3)
                a, b = input[i+(d-1)*count], input[i+(d+5)*count]
                output[i+(d-1)*count] = _cpem_i(k[j] * a - k[m] * b)
            end
            @inbounds for d = 7:9
                output[i+(d-1)*count] = complex(0.0)
            end
            return nothing
        end
        db = _cpem_curl(k, _cpem_vector(input, i, count, 3))
        de = _cpem_curl(k, _cpem_vector(input, i, count, 0))
        @inbounds for d = 1:3
            output[i+(d-1)*count] = db[d]
            output[i+(d+2)*count] = de[d]
            output[i+(d+5)*count] = _cpem_i(_cpem_dot(k, _cpem_vector(input, i, count, 3 + 3d)))
        end
    end
    return nothing
end

@inline function _cpem_max!(status, slot, v, i)
    if !isfinite(v)
        _ch_flag!(status, 8, i, slot)
    else
        _ciy_maximum!(status, slot, Float64(v))
    end
    return nothing
end

# Keep the original rounded residual and also bound the discarded terms
# from the represented endpoints and Fourier derivatives. Subtracting
# the opening field first can otherwise hide an entire small component.
@inline _cpem_delta(a, b) = _ciy_difference(_ciy_exact(Float64(a)), _ciy_exact(Float64(b)))
@inline _cpem_defect(row) = max(abs(row[1]), _ciy_abs_bound(row))

# The speed and the tolerance are fixed for this solve. With c between
# 2^-80 and 2^80 the FMA recovers the rounding error of c*c exactly.
function _cpem_speed_square(c, rounded, atol)
    tail = fma(Float64(c), Float64(c), -rounded)
    return iszero(tail) ? rounded : (; rounded, tail, atol = Float64(atol))
end

@inline function _cpem_ampere_bound(delta, curl, current, h, square, pair)
    c2 = square isa NamedTuple ? square.rounded : square
    rhs = _ciy_difference(_ciy_scale(c2, curl), _ciy_exact(Float64(current)))
    row = _ciy_difference(delta, _ciy_scale(h, rhs))
    if square isa NamedTuple
        # Check the equation with both represented factors of c. Preserve
        # the historical receipt only when this second bound also passes.
        extra = _ciy_scale(h, _ciy_scale(square.tail, curl))
        bound = _ciy_abs_bound(_ciy_difference(row, extra))
        bound <= square.atol || return bound
    end
    return pair ? _ciy_abs_bound(row) : _cpem_defect(row)
end

function _cpem_defects!(status, openE, openB, r0, E, B, J, r1, out, h, c2, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            for d = 1:9
                isfinite(out[i+(d-1)*count]) || _ch_flag!(status, 8, i, d)
            end
            if !iszero(h) && c2 !== nothing
                de = db = 0.0
                for d = 1:3
                    curlB = real(out[i+(d-1)*count]) / count
                    curlE = real(out[i+(d+2)*count]) / count
                    delta = _cpem_delta(E[d][i], openE[d][i])
                    re = _cpem_ampere_bound(delta, _ciy_exact(curlB), J[d][i], h, c2, false)
                    rb = _ciy_compensated_add(
                        _cpem_delta(B[d][i], openB[d][i]),
                        _ciy_scale(h, _ciy_exact(curlE)),
                    )
                    de = max(de, re)
                    db = max(db, _cpem_defect(rb))
                end
                _cpem_max!(status, 5, de, i)
                _cpem_max!(status, 6, db, i)
            end
            # A line-centered curl pass carries no divergence rows.
            r1 === nothing && return nothing
            if !iszero(h)
                continuity = _ciy_compensated_add(
                    _cpem_delta(r1[i], r0[i]),
                    _ciy_scale(h, _ciy_exact(real(out[i+8count]) / count)),
                )
                _cpem_max!(status, 9, _cpem_defect(continuity), i)
            end
            gauss = _cpem_delta(real(out[i+6count]) / count, r1[i])
            divB = real(out[i+7count]) / count
            _cpem_max!(status, 7, _cpem_defect(gauss), i)
            _cpem_max!(status, 8, divB, i)
        end
    end
    return nothing
end

function _cpem_fft!(
    s,
    w,
    fields,
    count,
    dc,
    legacy,
    old = nothing;
    initial = false,
    recheck = false,
)
    # The signed mean bins are free during the residual checks. Keep
    # the first pass's variation mask on the same device and stream.
    recheck && copyto!(w.dc, 1, w.varied, 1, 1)
    fill!(w.varied, 0)
    dc === nothing || fill!(dc, 0)
    # The signed deposition bins are idle during a field certificate.
    # Reuse one word per node for the component votes on its lines.
    lines = initial && ndims(first(fields)) > 1 ? view(s.raw, 1:count) : nothing
    lines === nothing || fill!(lines, Int64(0))
    _ch_enqueue!(
        s,
        "Maxwell input",
        _cpem_pack!,
        count,
        w.input,
        w.varied,
        dc,
        fields,
        legacy,
        initial,
        recheck ? w.dc : nothing,
        lines,
    )
    lines === nothing || _ch_enqueue!(
        s,
        "Maxwell line offsets",
        _cpem_center_lines!,
        count,
        w.input,
        fields,
        lines,
        recheck,
    )
    LinearAlgebra.mul!(w.input, w.forward, w.input)
    _ch_enqueue!(
        s,
        "Maxwell constants",
        _cpem_constants!,
        count,
        w.input,
        w.varied,
        dc,
        fields,
        legacy,
        old,
        initial,
    )
    return nothing
end
function _cpem_solve!(s, w, opening, f, h, c2, legacy = false, rounded_sum = false; retry = false)
    count = length(f.rho)
    initial = (opening.E..., opening.B...)
    old = legacy || rounded_sum ? (; h, atol = Float64(s.configuration.nonlinear_atol)) : nothing
    _cpem_fft!(s, w, (initial..., f.Jraw..., opening.rho, f.rho), count, w.dc, legacy, old)
    _ch_enqueue!(
        s,
        "Maxwell solve",
        _cpem_solve_modes!,
        count,
        w.output,
        w.input,
        s.g.k,
        h,
        c2,
        legacy,
        old === nothing ? w.varied : nothing,
    )
    LinearAlgebra.mul!(w.output, w.inverse, w.output)
    _ch_enqueue!(
        s,
        "Maxwell output",
        _cpem_unpack!,
        count,
        (f.E..., f.B..., f.J...),
        (w.mid.E..., w.mid.B...),
        initial,
        w.output,
        legacy ? nothing : w.input,
        f.Jraw,
        w.varied,
        (; wave = s.g.k, h, c2, old, retry),
    )
    return nothing
end

# On three points the Fourier derivative contains one conjugate
# pair. Each row is k/sqrt(3) times the difference of its neighbors.
# Work on each physical line to avoid mixing roundoff between lines.
@inline function _cpem_neighbors(field, axis, i)
    stride_d = stride(field, axis)
    position = ((i - 1) ÷ stride_d) % 3
    left = i + (position == 0 ? 2 : -1) * stride_d
    right = i + (position == 2 ? -2 : 1) * stride_d
    return left, right
end

@inline function _cpem_pair_delta(fields, wave, component, axis, i)
    axis > length(wave) && return _ciy_exact(0.0)
    @inbounds begin
        left, right = _cpem_neighbors(first(fields), axis, i)
        a = _cpem_delta(fields[component][right], fields[component][left])
        b = _cpem_delta(fields[component+6][right], fields[component+6][left])
        return _ciy_scale(0.5 * Float64(wave[axis][2]), _ciy_compensated_add(a, b))
    end
end

@inline function _cpem_pair_curl(fields, wave, d, i)
    axis = (d - 1) % 3 + 1
    j, k = _cye_next(axis, 3), _cye_previous(axis, 3)
    off = d <= 3 ? 3 : 0
    a = _cpem_pair_delta(fields, wave, off + k, j, i)
    b = _cpem_pair_delta(fields, wave, off + j, k, i)
    return _cpem_pair_scale(_ciy_difference(a, b))
end

@inline function _cpem_pair_scale(v)
    # Enclose 1/sqrt(3) by a high part and one spacing about its tail.
    x = _ciy_compensated_add(
        _ciy_scale(0x1.279a74590331cp-1, v),
        _ciy_scale(0x1.34863e0792bedp-55, v),
    )
    error = CUDA.mul_rp(0x1p-107, _ciy_abs_bound(v))
    return x[1], CUDA.sub_rm(x[2], error), CUDA.add_rp(x[3], error)
end

# Combine the signed terms before applying the common irrational
# weight. A small divergence may be the difference of two large terms.
@inline function _cpem_pair_divergence(fields, first_slot, wave, i)
    total = _ciy_exact(0.0)
    @inbounds for axis in eachindex(wave)
        field = fields[first_slot+axis-1]
        left, right = _cpem_neighbors(field, axis, i)
        delta = _cpem_delta(field[right], field[left])
        term = _ciy_scale(Float64(wave[axis][2]), delta)
        total = _ciy_compensated_add(total, term)
    end
    return _cpem_pair_scale(total)
end

function _cpem_pair_defects!(status, fields, currents, r0, r1, wave, h, c2, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            g = _cpem_pair_divergence(fields, 7, wave, i)
            d = _cpem_pair_divergence(fields, 10, wave, i)
            gauss = _ciy_difference(g, _ciy_exact(Float64(r1[i])))
            _cpem_max!(status, 7, _ciy_abs_bound(gauss), i)
            _cpem_max!(status, 8, _ciy_abs_bound(d), i)
            iszero(h) && return nothing
            j = _cpem_pair_divergence(currents, 1, wave, i)
            continuity = _ciy_compensated_add(_cpem_delta(r1[i], r0[i]), _ciy_scale(h, j))
            _cpem_max!(status, 9, _ciy_abs_bound(continuity), i)
        end
        @inbounds for d = 1:6
            curl = _cpem_pair_curl(fields, wave, d, i)
            delta = _cpem_delta(fields[d+6][i], fields[d][i])
            if d <= 3
                bound = _cpem_ampere_bound(delta, curl, currents[d][i], h, c2, true)
                _cpem_max!(status, 5, bound, i)
            else
                gap = _ciy_compensated_add(delta, _ciy_scale(h, curl))
                _cpem_max!(status, 6, _ciy_abs_bound(gap), i)
            end
        end
    end
    return nothing
end

# In vacuum the first Picard iterate of the midpoint equations only
# needs the two opening curls. Form these with separate line offsets.
# No endpoint from a failed inverse transform enters this proposal.
function _cpem_vacuum_trial!(
    status,
    fields,
    mid,
    opening,
    currents,
    out,
    h,
    c2,
    screen,
    wave,
    count,
)
    i = _ch_index()
    if i <= count
        T = eltype(fields[1])
        @inbounds for d = 1:6
            curl = if wave === nothing
                z = out[i+(d-1)*count]
                isfinite(z) || _ch_flag!(status, 8, i, d)
                real(z) / count
            else
                x = _cpem_pair_curl((opening..., opening...), wave, d, i)
                CUDA.add_rn(x[1], CUDA.add_rn(x[2], x[3]) * 0.5)
            end
            scale = d <= 3 ? h * c2 : -h
            a = Float64(opening[d][i])
            _, resolved = _cye_product(curl, scale)
            isfinite(curl) && resolved || _ch_flag!(status, 8, i, d)
            x = CUDA.fma_rn(scale, curl, a)
            if screen !== nothing
                # Select the coupled solve if the neglected feedback
                # or rounding of this estimate could use the tolerance.
                delta = Float64(T(x)) - a
                feedback = screen.gain * abs(delta) * (d <= 3 ? 1.0 : c2)
                rounding = abs(CUDA.fma_rn(-scale, curl, delta))
                if max(feedback, rounding) > screen.half || !isfinite(T(x))
                    # A neutral tracer with a signed zero velocity can
                    # still gather before the host reads this refusal.
                    mid[d][i] = opening[d][i]
                    CUDA.atomic_or!(pointer(status, 4), Int64(1))
                    continue
                end
            end
            v = _cpem_store(status, x, T, i, d, screen !== nothing)
            fields[d][i] = v
            mid[d][i] = _cpem_store(status, (a + Float64(v)) / 2, T, i, d + 9, screen !== nothing)
        end
        @inbounds for d = 1:3
            _ch_zero(currents[d][i]) || _ch_flag!(status, 5, i, d)
            fields[6+d][i] = zero(T)
        end
    end
    return nothing
end

function _cpem_line_curls!(s, w, fields, count)
    _ch_enqueue!(s, "Maxwell curl inputs", _cpem_curl_inputs!, count, w.input, fields)
    LinearAlgebra.mul!(w.input, w.forward, w.input)
    _ch_enqueue!(
        s,
        "Maxwell line derivatives",
        _cpem_derivatives!,
        count,
        w.output,
        w.input,
        s.g.k,
        Val(true),
        nothing,
    )
    LinearAlgebra.mul!(w.output, w.inverse, w.output)
    return nothing
end

function _cpem_vacuum_step!(s, w, opening, f, h, c2, screen, pair)
    count = length(f.rho)
    fields = (opening.E..., opening.B...)
    pair || _cpem_line_curls!(s, w, (fields..., fields...), count)
    _ch_enqueue!(
        s,
        "vacuum midpoint trial",
        _cpem_vacuum_trial!,
        count,
        (f.E..., f.B..., f.J...),
        (w.mid.E..., w.mid.B...),
        fields,
        f.Jraw,
        w.output,
        h,
        c2,
        screen,
        pair ? s.g.k : nothing,
    )
    return nothing
end

function _cpem_check!(s, w, opening, f, h, c2, legacy = false; line_curls = false, digits = nothing)
    count = length(f.rho)
    if line_curls
        fields = (opening.E..., opening.B..., f.E..., f.B...)
        _cpem_line_curls!(s, w, fields, count)
    else
        # A divergence-only recheck omits the Maxwell coefficients but
        # still needs the accepted duration for integrated continuity.
        recheck = c2 === nothing
        initial = iszero(h) || recheck
        a = initial ? f : (legacy ? w.mid : opening)
        fields = (a.E..., a.B..., f.E..., f.B..., f.J...)
        _cpem_fft!(s, w, fields, count, nothing, legacy || initial; initial, recheck)
        _ch_enqueue!(
            s,
            "Maxwell constraints",
            _cpem_derivatives!,
            count,
            w.output,
            w.input,
            s.g.k,
            Val(false),
            digits,
        )
        LinearAlgebra.mul!(w.output, w.inverse, w.output)
    end
    _ch_enqueue!(
        s,
        "Maxwell residuals",
        _cpem_defects!,
        count,
        opening.E,
        opening.B,
        opening.rho,
        f.E,
        f.B,
        f.J,
        line_curls ? nothing : f.rho,
        w.output,
        h,
        c2,
    )
    return nothing
end
