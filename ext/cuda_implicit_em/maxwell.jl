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
    return (; input, output, forward, inverse, mid)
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

# Every input in a batch has the same element type and shape.
# The upper bound leaves room for the unnormalized forward and
# backward transforms, multiplication by c² and the mode operators.
function _cpem_pack!(status, input, fields::NTuple{N}, count) where {N}
    i = _ch_index()
    if i <= count
        @inbounds for d = 1:15
            x = d <= N ? Float64(fields[d][i]) : 0.0
            if !_ch_supported(x) || abs(x) > 0x1p400
                _ch_flag!(status, 8, i, d)
                x = 0.0
            end
            input[i+(d-1)*count] = complex(x)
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

# With C = i k×, C² is |k|² times the transverse projection.
# J_parallel = i k Δρ/(h |k|²). The longitudinal electric field at
# the endpoint follows from the new charge. The zero mode instead
# evolves with the raw mean current, preserving uniform plasma waves.
@inline function _cpem_mode(k, E, B, J, r0, r1, h, c2)
    k2 = _cpem_dot(k, k)
    if iszero(k2)
        return (ntuple(d -> E[d] - h * J[d], Val(3)), B, J)
    end
    invk = inv(k2)
    el = _cpem_dot(k, E) * invk
    bl = _cpem_dot(k, B) * invk
    jl = _cpem_dot(k, J) * invk
    ec = -_cpem_i(r1) * invk
    jc = iszero(h) ? zero(jl) : _cpem_i(r1 - r0) * (invk / h)
    ce, cb, cj = _cpem_curl(k, E), _cpem_curl(k, B), _cpem_curl(k, J)
    a = h * h * c2 * k2 / 4
    gain = inv(1 + a)
    keep = (1 - a) * gain
    e = ntuple(Val(3)) do d
        keep * (E[d] - k[d] * el) + (h * gain) * (c2 * cb[d] - (J[d] - k[d] * jl)) + k[d] * ec
    end
    b = ntuple(Val(3)) do d
        keep * (B[d] - k[d] * bl) - (h * gain) * (ce[d] - (h / 2) * cj[d])
    end
    j = ntuple(d -> (J[d] - k[d] * jl) + k[d] * jc, Val(3))
    return e, b, j
end

function _cpem_solve_modes!(status, output, input, wave, h, c2, count)
    i = _ch_index()
    if i <= count
        k = _cpem_wave(wave, i)
        E = _cpem_vector(input, i, count, 0)
        B = _cpem_vector(input, i, count, 3)
        J = _cpem_vector(input, i, count, 6)
        @inbounds begin
            r0, r1 = input[i+9count], input[i+10count]
            e, b, j = _cpem_mode(k, E, B, J, r0, r1, h, c2)
            for d = 1:3
                output[i+(d-1)*count] = e[d]
                output[i+(d+2)*count] = b[d]
                output[i+(d+5)*count] = j[d]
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

function _cpem_unpack!(status, fields, mid, opening, output, count)
    i = _ch_index()
    if i <= count
        T = eltype(fields[1])
        @inbounds for d = 1:9
            a = output[i+(d-1)*count]
            isfinite(a) || _ch_flag!(status, 8, i, d)
            v = _cpem_store(status, real(a) / count, T, i, d)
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
# In particular the input is a fresh transform of the stored, rounded
# fields and the actual midpoint seen by the particles.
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
                    re =
                        (Float64(E[d][i]) - Float64(openE[d][i])) -
                        h * (c2 * curlB - Float64(J[d][i]))
                    rb = (Float64(B[d][i]) - Float64(openB[d][i])) + h * curlE
                    de = max(de, abs(re))
                    db = max(db, abs(rb))
                end
                _cpem_max!(status, 5, de, i)
                _cpem_max!(status, 6, db, i)
                continuity = (Float64(r1[i]) - Float64(r0[i])) + h * (real(out[i+8count]) / count)
                _cpem_max!(status, 9, continuity, i)
            end
            gauss = real(out[i+6count]) / count - Float64(r1[i])
            divB = real(out[i+7count]) / count
            _cpem_max!(status, 7, gauss, i)
            _cpem_max!(status, 8, divB, i)
        end
    end
    return nothing
end

function _cpem_fft!(s, w, fields, count)
    _ch_enqueue!(s, "Maxwell input", _cpem_pack!, count, w.input, fields)
    LinearAlgebra.mul!(w.input, w.forward, w.input)
    return nothing
end
function _cpem_solve!(s, w, opening, f, h, c2)
    count = length(f.rho)
    initial = (opening.E..., opening.B...)
    _cpem_fft!(s, w, (initial..., f.Jraw..., opening.rho, f.rho), count)
    _ch_enqueue!(s, "Maxwell solve", _cpem_solve_modes!, count, w.output, w.input, s.g.k, h, c2)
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
    )
    return nothing
end
function _cpem_check!(s, w, opening, f, h, c2)
    count = length(f.rho)
    _cpem_fft!(s, w, (w.mid.E..., w.mid.B..., f.E..., f.B..., f.J...), count)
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
