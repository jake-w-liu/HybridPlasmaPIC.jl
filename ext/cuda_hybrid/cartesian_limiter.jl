# The cap is common to all three ordinary fluxes, including components
# normal to a 1D or 2D calculation, and the diagonal Nyquist channels.
_cx_limited(c) = haskey(c, :electron_mass)

function _cx_closure(T, closure::_CH._FluxLimitedTransportClosure)
    gamma = _cx_normal(T(closure.γ), "adiabatic index")
    gamma > one(T) || throw(ArgumentError("CUDA adiabatic index must exceed one at grid precision"))
    _CH._electron_conductivity(closure, T)
    scalar = closure isa _CH.FluxLimitedConductingElectrons
    spitzer =
        scalar ? closure.conductivity === :spitzer :
        closure isa _CH.FieldAlignedSpitzerConductingElectrons
    parallel = Float64(scalar ? closure.κ : closure.κ_parallel)
    perpendicular = Float64(scalar ? closure.κ : closure.κ_perpendicular)
    # The law uses the original coefficients even for a Float32 grid.
    # Require them to have a supported representation at both precisions.
    alpha, electron_mass = Float64(closure.α), Float64(closure.electron_mass)
    reference = spitzer ? Float64(closure.reference_temperature) : 1.0
    for v in (parallel, perpendicular, alpha, electron_mass, reference)
        _ch_supported(v) && _ch_supported(T(v)) && (iszero(v) || T(v) > 0) ||
            throw(ArgumentError("CUDA flux coefficients must be normal or zero at grid precision"))
    end
    policy = scalar ? :isotropic_harmonic_spectral : :field_aligned_harmonic_spectral
    return (
        adiabatic = (;
            gamma,
            policy,
            parallel,
            perpendicular,
            alpha,
            electron_mass,
            reference,
            spitzer,
        ),
    )
end

@inline function _cx_heat_limits(p, n)
    u = Float64(p) / Float64(n)
    return (u, u, Float64(n))
end
@inline _cx_merge_limits(x, y) = (min(x[1], y[1]), max(x[2], y[2]), min(x[3], y[3]))

function _cx_heat_scale(st, p, n, h)
    c = st.configuration.adiabatic
    lo, hi, lower = mapreduce(_cx_heat_limits, _cx_merge_limits, p, n; init = (Inf, 0.0, Inf))
    isfinite(hi) && lower > 0 || throw(ArgumentError("invalid limited electron temperature"))
    if iszero(hi)
        iszero(maximum(p)) || throw(ArgumentError("unresolved limited electron temperature"))
        return nothing
    end
    lo >= floatmin(Float64) ||
        throw(ArgumentError("nonuniform limited conduction requires positive temperature"))
    if c.spitzer
        # Bound the unattenuated diffusivity on the current RK stage.
        # Round the largest quotient outward, square the inequality and
        # compare the remaining integer powers exactly on the host.
        Q = _CH._exact_rational
        peak = nextfloat(hi)
        isfinite(peak) &&
            (Q(h) * st.g.heat.rate)^2 * (Q(peak) / Q(c.reference))^5 <
            ((557 // 200) * Q(lower))^2 ||
            throw(ArgumentError("CUDA Spitzer heat exceeds the strict RK4 diffusion bound"))
    end
    return lo + (hi - lo) / 2
end

# Return the norm without squaring the largest component directly.
@inline function _cx_flux_norm(a)
    m = 0.0
    for z in a
        m = max(m, abs(real(z)), abs(imag(z)))
    end
    iszero(m) && return m
    total = 0.0
    for z in a
        total += abs2(real(z) / m) + abs2(imag(z) / m)
    end
    return m * sqrt(total)
end

@inline function _cx_harmonic(status, i, flux, p, n, alpha, mass, spitzer, reference)
    T = typeof(p)
    u = CUDA.div_rn(Float64(p), Float64(n))
    v = CUDA.div_rn(u, mass)
    a, valid = _cht_product(alpha, Float64(p))
    cap, safe = _cht_product(a, sqrt(v))
    valid && safe && _ch_supported(v) && cap > 0 || _ch_flag!(status, 10, i, 15)
    sigma = 1.0
    if spitzer
        ratio = CUDA.div_rn(u, reference)
        sigma = abs2(ratio) * sqrt(ratio)
        _ch_supported(sigma) && sigma > 0 || _ch_flag!(status, 10, i, 15)
    end
    magnitude = _cx_flux_norm(flux)
    raw, ok = _cht_product(sigma, magnitude)
    # Reserve headroom for the norm, the thermal scale and the final grid
    # conversion. The post-conversion check below includes inactive axes.
    bound = cap * (1.0 - 32eps(Float64) - 2Float64(eps(T)))
    s = CUDA.div_rn(raw, bound)
    gain = CUDA.div_rn(sigma, 1.0 + s)
    ok && _ch_supported(s) && _ch_supported(gain) && gain > 0 && (iszero(raw) || s > 0) ||
        _ch_flag!(status, 10, i, 15)
    rounded = map(flux) do z
        x = T(CUDA.mul_rn(real(z), gain))
        y = T(CUDA.mul_rn(imag(z), gain))
        _ch_supported(x) &&
            _ch_supported(y) &&
            (iszero(real(z)) || !iszero(x)) &&
            (iszero(imag(z)) || !iszero(y)) || _ch_flag!(status, 10, i, 15)
        complex(x, y)
    end
    _cx_flux_norm(rounded) <= cap * (1.0 - 8eps(Float64)) || _ch_flag!(status, 10, i, 15)
    return rounded
end

_cx_limited_flux!(status, g, B, p, n, k1, k2, alpha, mass, spitzer, ref, norm, count) =
    _cx_limited_flux!(status, g, B, p, n, k1, k2, alpha, mass, spitzer, ref, norm, 4, count)

function _cx_limited_flux!(
    status,
    gradients,
    B,
    p,
    n,
    parallel,
    perpendicular,
    alpha,
    mass,
    spitzer,
    reference,
    normalization,
    projection_policy,
    count,
)
    i = _ch_index()
    if i <= count
        @inbounds begin
            slopes = ntuple(Val(3)) do d
                d > length(gradients) && return zero(ComplexF64)
                a = gradients[d]
                x, y = real(a[i]), iseven(size(a, d)) ? imag(a[i]) : zero(normalization)
                u, ok = _cht_product(Float64(x), Float64(normalization))
                v, ok2 = _cht_product(Float64(y), Float64(normalization))
                ok && ok2 || _ch_flag!(status, 10, i, 9)
                complex(u, v)
            end
            b = parallel == perpendicular ? (1.0, 0.0, 0.0) : map(a -> Float64(a[i]), B)
            flux = ntuple(Val(3)) do d
                _cx_heat_projection(status, i, b, slopes, d, parallel, perpendicular, projection_policy)
            end
            result = _cx_harmonic(status, i, flux, p[i], n[i], alpha, mass, spitzer, reference)
            for d in eachindex(gradients)
                gradients[d][i] = result[d]
            end
        end
    end
    return nothing
end

# Subtract the reciprocal of a central temperature before summing,
# multiplying through by that positive temperature. The double-precision
# FMA retains the sign of n*center - p even near a uniform temperature.
@inline function _cx_entropy_term(h, p, n, center)
    numerator = fma(Float64(n), center, -Float64(p))
    # The multi-array reduction also infers the map on the host. Use
    # ordinary Float64 operations here, keeping the native range checks.
    contrast = numerator / Float64(p)
    value = Float64(h) * contrast
    _ch_supported(contrast) &&
        _ch_supported(value) &&
        (iszero(numerator) || !iszero(contrast)) &&
        (iszero(h) || iszero(contrast) || !iszero(value)) || return (NaN, NaN)
    return (value, abs(value))
end
@inline _cx_entropy_sum(x, y) = (x[1] + y[1], x[2] + y[2])

function _cx_entropy(rate, p, n, center)
    term(h, u, v) = _cx_entropy_term(h, u, v, center)
    net, scale = mapreduce(term, _cx_entropy_sum, rate, p, n; init = (0.0, 0.0))
    isfinite(scale) && net >= 64eps(Float64) * scale ||
        throw(ArgumentError("CUDA projected conductive entropy is negative or unresolved"))
    return nothing
end
