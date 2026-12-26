# Periodic Fourier conduction. The two parts of a complex inverse hold
# the odd derivative and the even-axis Nyquist mode. Only the odd
# components form a vector. Each Nyquist mode uses its own diagonal Kdd.
_cx_conducting(c) = haskey(c, :adiabatic) && haskey(c.adiabatic, :parallel)

function _cx_heat_metadata(m, config)
    _cx_conducting(config) || return nothing
    c = config.adiabatic
    bound = max(c.parallel, c.perpendicular)
    iszero(bound) && return nothing
    wave = map(k -> maximum(abs, k), m.kfull)
    all(_ch_supported, wave) || throw(ArgumentError("CUDA heat requires normal Fourier modes"))
    Q = _CH._exact_rational
    rate = Q(c.gamma - 1) * Q(bound) * sum(k -> Q(k)^2, wave)
    return (; wave, rate, tensor = c.parallel != c.perpendicular)
end

function _cx_heat_interval(st, n, h)
    heat = st.g.heat
    heat === nothing && return nothing
    Q = _CH._exact_rational
    Q(h) * heat.rate < (557 // 200) * Q(minimum(n)) ||
        throw(ArgumentError("CUDA hybrid spectral heat exceeds the strict RK4 diffusion bound"))
    return nothing
end

function _cx_nonzero_direction!(status, B, count)
    i = _ch_index()
    if i <= count
        @inbounds if iszero(B[1][i]) && iszero(B[2][i]) && iszero(B[3][i])
            _ch_flag!(status, 10, i, 7)
        end
    end
    return nothing
end

function _cx_direction(st, B)
    h = st.g.heat
    (h === nothing || !h.tensor) && return nothing
    return _ch_launch!(st, "nonzero magnetic direction", _cx_nonzero_direction!, length(B[1]), B)
end

# Subtract the temperature at the first cell on this coordinate line.
# Kahan's difference of products retains a gradient even when p/n and
# p0/n0 round to the same number. Reject unresolved intermediate range.
@inline function _cx_deviation(p, n, p0, n0)
    T = typeof(p)
    p == p0 && n == n0 && return zero(T), true
    a, b, c, d = Float64(p), Float64(n), Float64(p0), Float64(n0)
    cross, ok = _cht_product(c, b)
    first = fma(a, d, -cross)
    tail = fma(-c, b, cross)
    numerator = CUDA.add_rn(first, tail)
    denominator, valid = _cht_product(b, d)
    value = T(CUDA.div_rn(numerator, denominator))
    resolved =
        ok &&
        valid &&
        _cht_add_ok(first, tail, numerator) &&
        (iszero(a) || abs(a * d) >= floatmin(Float64)) &&
        _ch_supported(value) &&
        (iszero(numerator) || !iszero(value))
    return value, resolved
end

function _cx_thermal_input!(status, out, p, n, stride, extent, count)
    i = _ch_index()
    if i <= count
        start = i - ((i - 1) ÷ stride % extent) * stride
        @inbounds begin
            z, valid = _cx_deviation(p[i], n[i], p[start], n[start])
            valid || _ch_flag!(status, 10, i, 8)
            out[i] = complex(z)
        end
    end
    return nothing
end

@inline function _cx_heat_symbol(ik, nyquist, I, d)
    j = I[d]
    m = length(ik[d])
    @inbounds return iseven(m) && j == m ÷ 2 + 1 ? complex(zero(nyquist[d]), nyquist[d]) : ik[d][j]
end

function _cx_thermal_gradient!(status, out, ik, nyquist, d, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            I = CartesianIndices(size(out))[i]
            symbol = _cx_heat_symbol(ik, nyquist, I, d)
            out[i] = _ch_derivative(status, out[i], symbol, i, d)
        end
    end
    return nothing
end

# Use the convex diagonal form even for large contrast between the
# principal conductivities. Scaling B leaves its direction unchanged.
@inline function _cx_heat_projection(
    status,
    i,
    b,
    g::NTuple{D},
    d,
    parallel,
    perpendicular,
) where {D}
    scale = max(abs(b[1]), abs(b[2]), abs(b[3]))
    scale > 0 && isfinite(scale) || _ch_flag!(status, 10, i, 7)
    unit = map(x -> CUDA.div_rn(Float64(x), Float64(scale)), b)
    square = map(x -> CUDA.mul_rn(x, x), unit)
    for j = 1:3
        iszero(b[j]) || square[j] >= floatmin(Float64) || _ch_flag!(status, 10, i, 9)
    end
    rest = d == 1 ? square[2] + square[3] : d == 2 ? square[1] + square[3] : square[1] + square[2]
    norm2 = square[d] + rest
    k1, k2 = Float64(parallel), Float64(perpendicular)
    f, g0 = square[d] / norm2, rest / norm2
    axial, axial_ok = _cht_product(k1, f)
    transverse, transverse_ok = _cht_product(k2, g0)
    axial_ok && transverse_ok && (iszero(square[d]) || f > 0) && (iszero(rest) || g0 > 0) ||
        _ch_flag!(status, 10, i, 9)
    diag = clamp(axial + transverse, min(k1, k2), max(k1, k2))
    odd, valid = _cht_product(diag, Float64(real(g[d])))
    even, valid2 = _cht_product(diag, Float64(imag(g[d])))
    valid && valid2 && _ch_supported(diag) || _ch_flag!(status, 10, i, 9)
    for j = 1:D
        j == d && continue
        projection = unit[d] * unit[j] / norm2
        k, validk = _cht_product(k1 - k2, projection)
        validk && (iszero(unit[d]) || iszero(unit[j]) || !iszero(projection)) ||
            _ch_flag!(status, 10, i, 9)
        added, ok = _cht_product(k, Float64(real(g[j])))
        updated = CUDA.add_rn(odd, added)
        ok && _cht_add_ok(odd, added, updated) || _ch_flag!(status, 10, i, 9)
        odd = updated
    end
    T = typeof(parallel)
    x, y = T(odd), T(even)
    _ch_supported(x) &&
        _ch_supported(y) &&
        (iszero(odd) || !iszero(x)) &&
        (iszero(even) || !iszero(y)) || _ch_flag!(status, 10, i, 9)
    return complex(x, y)
end

function _cx_tensor_flux!(status, gradients, B, parallel, perpendicular, normalization, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            b = map(a -> a[i], B)
            slopes = ntuple(Val(length(gradients))) do d
                a = gradients[d]
                x, y = real(a[i]), iseven(size(a, d)) ? imag(a[i]) : zero(parallel)
                u, valid = _cht_product(x, normalization)
                v, valid2 = _cht_product(y, normalization)
                valid && valid2 || _ch_flag!(status, 10, i, 9)
                complex(u, v)
            end
            for d in eachindex(gradients)
                gradients[d][i] =
                    _cx_heat_projection(status, i, b, slopes, d, parallel, perpendicular)
            end
        end
    end
    return nothing
end

function _cx_heat_mode!(status, out, inputs, ik, nyquist, tensor, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            I = CartesianIndices(size(out))[i]
            total = zero(eltype(out))
            for d in eachindex(inputs)
                symbol = _cx_heat_symbol(ik, nyquist, I, d)
                value = _ch_derivative(status, inputs[d][i], symbol, i, d)
                # Constant conductivity uses the true second derivative.
                total += tensor ? value : _ch_derivative(status, value, symbol, i, d)
            end
            isfinite(total) || _ch_flag!(status, 10, i, 10)
            out[i] = total
        end
    end
    return nothing
end

function _cx_heat!(st, rate, p, n, B)
    heat = st.g.heat
    heat === nothing && return false
    c = st.configuration.adiabatic
    T, count = eltype(p), length(p)
    fft = st.fourier
    inputs = ntuple(i -> fft.inputs[i], ndims(p))
    normalization = one(T) / count
    fill!(st.status, Int64(0))
    stride = 1
    for (d, buf) in pairs(inputs)
        _ch_enqueue!(
            st,
            "thermal deviations",
            _cx_thermal_input!,
            count,
            buf,
            p,
            n,
            stride,
            size(p, d),
        )
        stride *= size(p, d)
        LinearAlgebra.mul!(buf, fft.forward, buf)
        if heat.tensor
            _ch_enqueue!(
                st,
                "thermal gradient",
                _cx_thermal_gradient!,
                count,
                buf,
                st.g.ik,
                heat.wave,
                d,
            )
            LinearAlgebra.mul!(buf, fft.inverse, buf)
        end
    end
    factor = c.gamma - one(T)
    if heat.tensor
        _ch_enqueue!(
            st,
            "heat flux tensor",
            _cx_tensor_flux!,
            count,
            inputs,
            B,
            c.parallel,
            c.perpendicular,
            normalization,
        )
        for buf in inputs
            LinearAlgebra.mul!(buf, fft.forward, buf)
        end
    else
        factor = _cx_normal(factor * c.parallel, "conductive pressure coefficient")
    end
    _ch_enqueue!(
        st,
        "thermal divergence",
        _cx_heat_mode!,
        count,
        fft.accumulator,
        inputs,
        st.g.ik,
        heat.wave,
        heat.tensor,
    )
    LinearAlgebra.mul!(fft.accumulator, fft.inverse, fft.accumulator)
    _ch_enqueue!(
        st,
        "heat inverse",
        _ch_fft_store!,
        count,
        rate,
        fft.accumulator,
        normalization,
        one(T),
    )
    _ch_status!(st.status, st.stream, "Cartesian spectral heat")
    _ch_launch!(st, "conservative heat", _cht_source!, count, rate, sum(rate) / count, factor)
    return true
end
