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

# Subtract the two stored densities at the node. In Fourier space a
# small change can disappear behind an unrelated static charge, even
# with complex binary64 transforms. Only the solve uses an 11-field
# batch. Its last two entries are the increment and the endpoint.
@inline function _cpem_input(fields::NTuple{N}, d, i, legacy) where {N}
    @inbounds x = Float64(fields[d][i])
    if N == 11 && d == 10
        @inbounds y = Float64(fields[11][i])
        return CUDA.sub_rn(y, x)
    elseif N == 15 && d <= 6 && !legacy
        # Curl annihilates constants. Subtract the first node's midpoint
        # before rounding the row for the transform. Half a spacing can
        # otherwise disappear at every node of a strong guide field.
        @inbounds begin
            a, r = _cx_two_sum(x, Float64(fields[d+6][i]))
            b, t = _cx_two_sum(Float64(fields[d][1]), Float64(fields[d+6][1]))
        end
        z, e = _cx_two_sum(a, -b)
        return CUDA.add_rn(z, CUDA.add_rn(e, CUDA.sub_rn(r, t))) / 2
    end
    return x
end

# Every input in a batch has the same element type and shape.
# The upper bound leaves room for the unnormalized forward and
# backward transforms, multiplication by c² and the mode operators.
function _cpem_pack!(status, input, varied, dc, fields::NTuple{N}, legacy, count) where {N}
    i = _ch_index()
    if i <= count
        field = first(fields)
        idx = CartesianIndices(size(field))[i]
        origin = ntuple(a -> i - (idx[a] - 1) * stride(field, a), Val(ndims(field)))
        changes = Int64(0)
        @inbounds for d = 1:15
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
                    if x != _cpem_input(fields, d, origin[a], legacy)
                        changes |= Int64(1) << (3 * (d - 1) + a - 1)
                    end
                end
            end
            input[i+(d-1)*count] = complex(x)
        end
        iszero(changes) || CUDA.atomic_or!(pointer(varied), changes)
    end
    return nothing
end

# If no line varies along an axis, every nonzero frequency along that
# axis has zero amplitude. Odd-length FFTs can leak a constant into
# other modes. Reimpose only these exact symmetries, even for Float32
# inputs. Keep every mode on an axis with any observed variation.
function _cpem_constants!(status, input, varied, dc, fields::NTuple{N}, legacy, count) where {N}
    i = _ch_index()
    if i <= count
        idx = CartesianIndices(size(first(fields)))[i]
        modes = Int64(0)
        for a = 1:ndims(first(fields))
            idx[a] != 1 && (modes |= Int64(1) << (a - 1))
        end
        @inbounds changes = varied[1]
        @inbounds for d = 1:N
            axes = (changes >> (3 * (d - 1))) & Int64(7)
            if !legacy && dc !== nothing && d <= 9 && i == 1
                # The solve keeps DC in physical units. Multiplying by the
                # transform length can make two adjacent constants equal.
                mean =
                    iszero(axes) ? _cpem_input(fields, d, 1, legacy) :
                    _cyp_bin_value(dc, 9, d) / count
                input[1+(d-1)*count] = complex(mean)
            elseif !iszero(modes & ~axes)
                input[i+(d-1)*count] = complex(0.0)
            elseif iszero(axes)
                input[i+(d-1)*count] = complex(_cpem_input(fields, d, 1, legacy) * count)
            elseif legacy && dc !== nothing && d <= 9 && i == 1
                input[1+(d-1)*count] = complex(_cyp_bin_value(dc, 9, d))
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

# With C = i k×, C² is |k|² times the transverse projection.
# J_parallel = i k Δρ/(h |k|²). The longitudinal electric field at
# the endpoint follows from the new charge. The zero mode instead
# evolves with the raw mean current, preserving uniform plasma waves.
@inline function _cpem_mode(k, E, B, J, change, r1, h, c2, legacy)
    k2 = _cpem_dot(k, k)
    if iszero(k2)
        legacy && return (ntuple(d -> E[d] - h * J[d], Val(3)), B, J)
        e = ntuple(d -> complex(CUDA.fma_rn(-h, real(J[d]), real(E[d]))), Val(3))
        return e, B, J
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
    j = ntuple(d -> _cpem_perp(J, k, jl, d) + k[d] * jc, Val(3))
    return e, b, j
end

function _cpem_solve_modes!(status, output, input, wave, h, c2, legacy, count)
    i = _ch_index()
    if i <= count
        k = _cpem_wave(wave, i)
        E = _cpem_vector(input, i, count, 0)
        B = _cpem_vector(input, i, count, 3)
        J = _cpem_vector(input, i, count, 6)
        @inbounds begin
            change, r1 = input[i+9count], input[i+10count]
            e, b, j = _cpem_mode(k, E, B, J, change, r1, h, c2, legacy)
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

@inline function _cpem_store(status, x, T, i, d)
    v = T(x)
    if !_ch_supported(v) || (!iszero(x) && iszero(v))
        _ch_flag!(status, 8, i, d)
        return zero(T)
    end
    return v
end

function _cpem_unpack!(status, fields, mid, opening, output, means, count)
    i = _ch_index()
    if i <= count
        T = eltype(fields[1])
        @inbounds for d = 1:9
            a = output[i+(d-1)*count]
            isfinite(a) || _ch_flag!(status, 8, i, d)
            x = real(a) / count
            means === nothing || (x += real(means[1+(d-1)*count]))
            v = _cpem_store(status, x, T, i, d)
            fields[d][i] = v
            if d <= 6
                m = (Float64(opening[d][i]) + Float64(v)) / 2
                mid[d][i] = _cpem_store(status, m, T, i, d + 9)
            end
        end
    end
    return nothing
end

# Evaluate Maxwell and continuity independently of the elimination.
# Form the curls from a fresh transform of the stored endpoints.
# The particles also check the rounded midpoint used by the predictor.
function _cpem_derivatives!(status, output, input, wave, count)
    i = _ch_index()
    if i <= count
        k = _cpem_wave(wave, i)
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

function _cpem_defects!(status, openE, openB, r0, E, B, J, r1, out, h, c2, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            for d = 1:9
                isfinite(out[i+(d-1)*count]) || _ch_flag!(status, 8, i, d)
            end
            if !iszero(h)
                de = db = 0.0
                for d = 1:3
                    curlB = real(out[i+(d-1)*count]) / count
                    curlE = real(out[i+(d+2)*count]) / count
                    rhs = _ciy_difference(
                        _ciy_scale(c2, _ciy_exact(curlB)),
                        _ciy_exact(Float64(J[d][i])),
                    )
                    re = _ciy_difference(_cpem_delta(E[d][i], openE[d][i]), _ciy_scale(h, rhs))
                    rb = _ciy_compensated_add(
                        _cpem_delta(B[d][i], openB[d][i]),
                        _ciy_scale(h, _ciy_exact(curlE)),
                    )
                    de = max(de, _cpem_defect(re))
                    db = max(db, _cpem_defect(rb))
                end
                _cpem_max!(status, 5, de, i)
                _cpem_max!(status, 6, db, i)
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

function _cpem_fft!(s, w, fields, count, dc, legacy)
    fill!(w.varied, 0)
    dc === nothing || fill!(dc, 0)
    _ch_enqueue!(s, "Maxwell input", _cpem_pack!, count, w.input, w.varied, dc, fields, legacy)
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
    )
    return nothing
end
function _cpem_solve!(s, w, opening, f, h, c2, legacy = false)
    count = length(f.rho)
    initial = (opening.E..., opening.B...)
    _cpem_fft!(s, w, (initial..., f.Jraw..., opening.rho, f.rho), count, w.dc, legacy)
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
    )
    return nothing
end
function _cpem_check!(s, w, opening, f, h, c2, legacy = false)
    count = length(f.rho)
    a = iszero(h) ? f : (legacy ? w.mid : opening)
    _cpem_fft!(s, w, (a.E..., a.B..., f.E..., f.B..., f.J...), count, nothing, legacy)
    _ch_enqueue!(s, "Maxwell constraints", _cpem_derivatives!, count, w.output, w.input, s.g.k)
    LinearAlgebra.mul!(w.output, w.inverse, w.output)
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
        f.rho,
        w.output,
        h,
        c2,
    )
    return nothing
end
