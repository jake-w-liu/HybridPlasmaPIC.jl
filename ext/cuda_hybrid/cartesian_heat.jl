# Periodic Fourier conduction. The two parts of a complex inverse hold
# the odd derivative and the even-axis Nyquist mode. Only the odd
# components form a vector. Each Nyquist mode uses its own diagonal Kdd.
include("cartesian_limiter.jl")
include("cartesian_faces.jl")
_cx_conducting(c) = haskey(c, :adiabatic) && haskey(c.adiabatic, :parallel)

function _cx_heat_metadata(m, config)
    _cx_conducting(config) || return nothing
    c = config.adiabatic
    bound = max(c.parallel, c.perpendicular)
    iszero(bound) && return nothing
    if _cx_paired(c)
        Q = _CH._exact_rational
        rate = Q(c.gamma - 1) * Q(bound) * sum(dx -> 4 / Q(dx)^2, m.dx)
        return (; wave = nothing, rate, tensor = c.parallel != c.perpendicular)
    end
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
    c = st.configuration.adiabatic
    _cx_limited(c) && c.spitzer && return nothing
    if _cx_paired(c)
        Q(h) * heat.rate < (557 // 200) * Q(minimum(n)) ||
            throw(ArgumentError("CUDA hybrid paired faces exceed the strict RK4 diffusion bound"))
        return nothing
    end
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
@inline function _cx_deviation(p, n, p0, n0, legacy)
    T = typeof(p)
    p == p0 && n == n0 && return zero(T), true
    a, b, c, d = Float64(p), Float64(n), Float64(p0), Float64(n0)
    direct = CUDA.mul_rn(a, d)
    cross, ok = _cht_product(c, b)
    denominator, valid = _cht_product(b, d)
    # A normal 106-bit product can have a residual below Float64 range.
    # Keep the original product checks, then lift both products and the
    # denominator by the same exact power of two before cancellation.
    # Below 2^-915 each positive normal factor is < 2^107. The lift
    # keeps even the lowest bit of a product near 2^-1022 normal.
    if !legacy && min(direct, cross) >= floatmin(Float64) && max(direct, cross) < 0x1.0p-915
        a = CUDA.mul_rn(a, 0x1.0p128)
        b = CUDA.mul_rn(b, 0x1.0p128)
        cross = CUDA.mul_rn(cross, 0x1.0p128)
        denominator = CUDA.mul_rn(denominator, 0x1.0p128)
    end
    first = fma(a, d, -cross)
    tail = fma(-c, b, cross)
    numerator = CUDA.add_rn(first, tail)
    value = T(CUDA.div_rn(numerator, denominator))
    resolved =
        ok &&
        valid &&
        _cht_add_ok(first, tail, numerator) &&
        (iszero(a) || abs(direct) >= floatmin(Float64)) &&
        _ch_supported(value) &&
        (iszero(numerator) || !iszero(value))
    return value, resolved
end

function _cx_thermal_input!(status, out, p, n, stride, extent, legacy, count)
    i = _ch_index()
    if i <= count
        start = i - ((i - 1) ÷ stride % extent) * stride
        @inbounds begin
            z, valid = _cx_deviation(p[i], n[i], p[start], n[start], legacy)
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

# The weaker eigenspace can be smaller than one ulp of the stronger.
# Never form diagonals and off-diagonals independently for the odd modes.
# Use power-of-two scaling (preserving parallelism), FMA product tails
# and a compensated dot for the parallel or double-cross projection.
@inline function _cx_two_sum(x, y)
    z = CUDA.add_rn(x, y)
    b = CUDA.add_rn(z, -x)
    a = CUDA.add_rn(z, -b)
    return z, CUDA.add_rn(CUDA.add_rn(x, -a), CUDA.add_rn(y, -b))
end

# Include every product residual independently. A single running tail
# can swallow a third term, even if the other two products cancel
# exactly. The words are stored smallest first.
@inline _cx_expand(::Tuple{}, y) = (y,)
@inline function _cx_expand(x, y)
    hi, lo = _cx_two_sum(first(x), y)
    return (lo, _cx_expand(Base.tail(x), hi)...)
end

@inline function _cx_flux_product(status, i, x, y)
    p, ok = _cht_product(x, y)
    # For normal inputs each significand has at most 53 bits. Below
    # this threshold an exact product can have bits below 2^-1074.
    ok && (iszero(p) || abs(p) >= 0x1.0p-968) || _ch_flag!(status, 10, i, 9)
    return fma(x, y, -p), p
end

@inline function _cx_flux_terms(status, i, x::NTuple{D}, y) where {D}
    a = _cx_flux_product(status, i, x[1], y[1])
    l, h = _cx_flux_product(status, i, x[2], y[2])
    b = _cx_expand(_cx_expand(a, l), h)
    return if D == 3
        t, s = _cx_flux_product(status, i, x[3], y[3])
        _cx_expand(_cx_expand(b, t), s)
    else
        b
    end
end

@inline function _cx_flux_sum(status, i, c)
    z = 0.0
    for v in c
        z = CUDA.add_rn(z, v)
    end
    _ch_supported(z) || _ch_flag!(status, 10, i, 9)
    return z
end

@inline _cx_flux_dot(status, i, x, y) = _cx_flux_sum(status, i, _cx_flux_terms(status, i, x, y))

# Recompute a cancelling component of B × (g × B) without rounding
# either inner determinant first. Scaling its four-word expansion
# requires at most eight words, including all four product residuals.
@noinline function _cx_cross_sum(status, i, x, y, a, b)
    words = ntuple(_ -> 0.0, Val(16))
    n = 0
    @inbounds for (factor, terms) in ((x, a), (y, b)), word in terms
        for term in _cx_flux_product(status, i, factor, word)
            iszero(term) && continue
            for j = 1:n
                term, low = _cx_two_sum(words[j], term)
                words = Base.setindex(words, low, j)
            end
            n += 1
            words = Base.setindex(words, term, n)
        end
    end
    return _cx_flux_sum(status, i, words)
end

# A nonzero weak response can cancel the projected contrast. Keep both
# eigenvalues separate and grow an expansion for the whole numerator:
# k1*B_d*(B⋅v) + k2*∑_{j≠d} B_j*(B_j*v_d - B_d*v_j).
# There are seven four-factor products, with at most eight words each.
@inline _cx_mixed_replace(words, value, index) =
    ntuple(j -> ifelse(index == j, value, words[j]), Val(56))
@noinline function _cx_mixed_flux(status, i, u, norm2, v, d, k1, k2)
    words = ntuple(_ -> 0.0, Val(56))
    n = 0
    @inbounds for j = 1:3
        for branch = 1:(j == d ? 1 : 3)
            a = branch == 1 ? k1 : branch == 2 ? k2 : -k2
            b = branch == 2 ? u[j] : u[d]
            x = branch == 2 ? v[d] : v[j]
            (iszero(b) || iszero(u[j]) || iszero(x)) && continue
            for r in _cx_flux_product(status, i, u[j], x)
                iszero(r) && continue
                for s in _cx_flux_product(status, i, b, r)
                    iszero(s) && continue
                    for term in _cx_flux_product(status, i, a, s)
                        iszero(term) && continue
                        used = 0
                        for l = 1:n
                            term, low = _cx_two_sum(words[l], term)
                            iszero(low) && continue
                            used += 1
                            words = _cx_mixed_replace(words, low, used)
                        end
                        n = used
                        if !iszero(term)
                            n += 1
                            words = _cx_mixed_replace(words, term, n)
                        end
                    end
                end
            end
        end
    end
    total = 0.0
    @inbounds for j = 1:n
        total = CUDA.add_rn(total, words[j])
    end
    value = CUDA.div_rn(total, norm2)
    _ch_supported(value) && (iszero(total) || !iszero(value)) || _ch_flag!(status, 10, i, 9)
    return value
end

@inline function _cx_odd_flux(
    status,
    i,
    unit,
    norm2,
    g::NTuple{D},
    d,
    k1,
    k2,
    projection_policy,
) where {D}
    v = ntuple(j -> j <= D ? Float64(real(g[j])) : 0.0, Val(3))
    weak, valid = _cht_product(min(k1, k2), v[d])
    valid || _ch_flag!(status, 10, i, 9)
    k1 == k2 && return weak
    if k1 > k2
        dot = _cx_flux_dot(status, i, unit, v)
        projected, ok = _cht_product(unit[d], dot)
        ok || _ch_flag!(status, 10, i, 9)
    else
        j, k = d == 1 ? (2, 3) : d == 2 ? (3, 1) : (1, 2)
        x, y = unit[j], unit[k]
        a = _cx_flux_terms(status, i, (x, -unit[d]), (v[d], v[j]))
        b = _cx_flux_terms(status, i, (y, -unit[d]), (v[d], v[k]))
        u, w = _cx_flux_sum(status, i, a), _cx_flux_sum(status, i, b)
        projected = _cx_flux_dot(status, i, (x, y), (u, w))
        if projection_policy >= 3 && abs(projected) < max(abs(x * u), abs(y * w)) / 8
            projected = _cx_cross_sum(status, i, x, y, a, b)
        end
    end
    share = CUDA.div_rn(projected, norm2)
    strong, safe = _cht_product(abs(k1 - k2), share)
    odd = CUDA.add_rn(weak, strong)
    safe &&
        _ch_supported(share) &&
        (iszero(projected) || !iszero(share)) &&
        _cht_add_ok(weak, strong, odd) || _ch_flag!(status, 10, i, 9)
    if projection_policy >= 4 && abs(odd) < max(abs(weak), abs(strong)) / 8
        return _cx_mixed_flux(status, i, unit, norm2, v, d, k1, k2)
    end
    return odd
end

# Even-axis Nyquist channels are independent and use the convex diagonal.
@inline function _cx_heat_projection(
    status,
    i,
    b,
    g::NTuple{D},
    d,
    parallel,
    perpendicular,
    projection_policy,
) where {D}
    scale = max(abs(b[1]), abs(b[2]), abs(b[3]))
    scale > 0 && isfinite(scale) || _ch_flag!(status, 10, i, 7)
    leading = reinterpret(Float64, reinterpret(UInt64, Float64(scale)) & 0x7ff0000000000000)
    unit = map(x -> CUDA.div_rn(Float64(x), leading), b)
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
    odd = _cx_odd_flux(status, i, unit, norm2, g, d, k1, k2, projection_policy)
    even, valid = _cht_product(diag, Float64(imag(g[d])))
    valid && _ch_supported(diag) || _ch_flag!(status, 10, i, 9)
    T = typeof(parallel)
    x, y = T(odd), T(even)
    _ch_supported(x) &&
        _ch_supported(y) &&
        (iszero(odd) || !iszero(x)) &&
        (iszero(even) || !iszero(y)) || _ch_flag!(status, 10, i, 9)
    return complex(x, y)
end

_cx_tensor_flux!(status, g, B, k1, k2, norm, count) =
    _cx_tensor_flux!(status, g, B, k1, k2, norm, 4, count)

function _cx_tensor_flux!(
    status,
    gradients,
    B,
    parallel,
    perpendicular,
    normalization,
    projection_policy,
    count,
)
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
                gradients[d][i] = _cx_heat_projection(
                    status,
                    i,
                    b,
                    slopes,
                    d,
                    parallel,
                    perpendicular,
                    projection_policy,
                )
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

function _cx_heat!(st, rate, p, n, B, h = st.dt / st.NB, policy = _cx_policy(st))
    heat = st.g.heat
    heat === nothing && return false
    c = st.configuration.adiabatic
    legacy, projection_policy = policy == _CH_POLICY, policy
    _cx_paired(c) && return _cx_paired_heat!(st, rate, p, n, B, c, legacy, projection_policy)
    limited = _cx_limited(c)
    center = limited ? _cx_heat_scale(st, p, n, h) : nothing
    if limited && center === nothing
        # Cold pressure skips the flux kernel, including its direction
        # check. An anisotropic closure still needs B on RK trial fields.
        _cx_direction(st, B)
        return false
    end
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
            legacy,
        )
        stride *= size(p, d)
        LinearAlgebra.mul!(buf, fft.forward, buf)
        if heat.tensor || limited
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
    if heat.tensor || limited
        if limited
            _ch_enqueue!(
                st,
                "harmonic heat flux",
                _cx_limited_flux!,
                count,
                inputs,
                B,
                p,
                n,
                c.parallel,
                c.perpendicular,
                c.alpha,
                c.electron_mass,
                c.spitzer,
                c.reference,
                normalization,
                projection_policy,
            )
        else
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
                projection_policy,
            )
        end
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
        heat.tensor || limited,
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
    limited && _cx_entropy(rate, p, n, center)
    return true
end
