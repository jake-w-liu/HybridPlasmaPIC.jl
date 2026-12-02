"""
Linear, nonretarded response of a specular electron plasma next to vacuum. Frequencies
are in ωₚ, velocities in v₀, and signed tangential wave numbers in ωₚ/v₀. The convention
is exp[i(ωt − ky)]: a damped pole has **positive** imaginary part. Not a PIC boundary.
"""
module TPSSurface

using LinearAlgebra: SymTridiagonal, eigen

export MatchedFamily, bulk_dielectric, surface_denominator, surface_pole, damping_contrast

"""
    MatchedFamily(; p=2, U=0.65, d=0.9, alpha=1)

Binomial mixture from *Surface-Wave Sensitivity to Velocity Correlations at Zero Bulk
Current and Heat Flux*. `alpha=1` correlates the alternating tangential drift with the
normal variance, `alpha=-1` reverses that assignment, and `alpha=0` factorizes vᵧ from
(vₓ,v_z). All three preserve the Cartesian marginals and moments through degree `2p`.
"""
struct MatchedFamily
    p::Int
    U::Float64
    d::Float64
    alpha::Float64

    function MatchedFamily(; p::Int = 2, U::Real = 0.65, d::Real = 0.9, alpha::Real = 1)
        p >= 1 && ldexp(1.0, -p) > 0 || throw(ArgumentError("need representable 2^(-p), p ≥ 1"))
        u, spread, a = Float64(U), Float64(d), Float64(alpha)
        0 <= u < 1 || throw(ArgumentError("U must be in [0, 1)"))
        0 <= spread < 1 || throw(ArgumentError("d must be in [0, 1)"))
        -1 <= a <= 1 || throw(ArgumentError("alpha must be in [-1, 1]"))
        return new(p, u, spread, a)
    end
end

# (weight, tangential drift, normal standard deviation); σᵧ² = 1 − U² for all j.
function _populations(f::MatchedFamily)
    pops = NTuple{3,Float64}[]
    w = ldexp(1.0, -f.p)
    for j = 0:f.p
        u = iseven(j) ? f.U : -f.U
        sx = sqrt(1 - f.d + (2 * f.d / f.p) * j)
        for s in (1, -1)
            mass = w * ((1 + s * f.alpha) / 2)
            mass > 0 && push!(pops, (mass, s * u, sx))
        end
        w *= (f.p - j) / (j + 1)
    end
    return pops
end

# Golub–Welsch for the Legendre measure on [0,1]. Only LinearAlgebra is required.
function _rule(n::Int)
    n >= 2 || throw(ArgumentError("Gauss–Legendre order must be at least two"))
    offdiag = [j / sqrt(4.0 * j^2 - 1) for j = 1:(n-1)]
    eig = eigen(SymTridiagonal(zeros(n), offdiag))
    return (x = (eig.values .+ 1) ./ 2, w = eig.vectors[1, :] .^ 2)
end

const _ROT = cis(-π / 6) # the rotated Gaussian decays: cos(2β) > 0
const _TAIL = 52.0       # choose the time endpoint at an exp(-52) envelope

# Gaussian characteristic function: χ = ∫ t exp[-i z t − σ²t²/2] dt, z = ω − ku.
# Set t = L exp(-iβ) x. Both the cold endpoint and the short-time layer at large q
# must be resolved: choose L per population so a L + b L² = _TAIL, with
# a = −Re(-iz exp(-iβ)), b = σ² cos(2β)/2. No Faddeeva or asymptotic frequency fit.
function _response(z, sigma, rule)
    a = -real(-im * z * _ROT)
    a >= 0 || throw(DomainError(z, "frequency outside non-growing rotated-time envelope"))
    scale = a + hypot(a, sqrt(2 * _TAIL * real(_ROT^2)) * sigma)
    scale > 0 && isfinite(scale) || throw(DomainError(scale, "singular Gaussian timescale"))
    tmax = (2 * _TAIL / scale) * _ROT
    linear = -im * z * tmax
    quad = -(sigma * tmax)^2 / 2
    # As a→0 with a narrow projected Gaussian the exponential can wind many times
    # before decaying. A finite low-order rule can then give a huge but finite χ,
    # even in the cold limit. Bound the excursion on the unit interval relative to
    # the polynomial quadrature order, rather than returning an aliased integral.
    abs(linear) + abs(quad) <= 2 * length(rule.x) || throw(
        ArgumentError(
            "time quadrature under-resolves the rotated exponential at z=$z; increase nt",
        ),
    )
    value = deriv = 0.0im
    for i in eachindex(rule.x)
        x = rule.x[i]
        term = rule.w[i] * x * exp(x * (linear + x * quad))
        value += term
        deriv += x * term
    end
    # Differentiate the physical integral under the sign of integration (−it),
    # not the scale or the truncated quadrature used to evaluate it.
    return tmax^2 * value, -im * tmax^3 * deriv
end

function _dielectric(pops, ky_thermal, q, k, omega, time_rule)
    epsilon, slope = 1.0 + 0.0im, 0.0im
    for (w, u, sx) in pops
        chi, dchi = _response(omega - k * u, hypot(q * sx, ky_thermal), time_rule)
        epsilon += w * chi
        slope += w * dchi
    end
    isfinite(epsilon) && isfinite(slope) || error("nonfinite dielectric at q=$q, k=$k, ω=$omega")
    return epsilon, slope
end

function _finite_k(k::Real)
    v = Float64(k)
    isfinite(v) || throw(ArgumentError("wave number must be finite"))
    return v
end

function _frequency(omega::Number)
    z = ComplexF64(omega)
    isfinite(z) || throw(ArgumentError("frequency must be finite"))
    return z
end

"""
    bulk_dielectric(f, q, k, omega; nt=96)

Projected longitudinal dielectric at normal and signed tangential wave numbers `(q,k)`.
Uses the rotated time integral in the frequency region where its linear envelope is
non-growing for every component. `q=0` is propagation along the drifts, not a surface.
`nt` is the time quadrature order; an under-resolved contour excursion is rejected.
This single-resolution diagnostic does not perform a refinement test.
"""
function bulk_dielectric(f::MatchedFamily, q::Real, k::Real, omega::Number; nt::Int = 96)
    qv, kv, z = _finite_k(q), _finite_k(k), _frequency(omega)
    return first(_dielectric(_populations(f), kv * sqrt(1 - f.U^2), qv, kv, z, _rule(nt)))
end

# Integrate (2/π)|k| dq/(q²+k²) on [0,|k|], [|k|,Q], [Q,∞), Q=max(1,|k|).
# Rescaling the first interval retains the cold mass while the last two still resolve
# kinetic q~1 as k→0. The middle rule is uniform in log q; the last uses q=Q/x.
function _normal_rule(k, nq)
    a = abs(k)
    a > 0 || throw(ArgumentError("surface wave number must be nonzero (use the k→0 limit)"))
    Q = max(1.0, a)
    span = log(Q) - log(a)
    r = _rule(nq)
    q, weight = Float64[], Float64[]
    for (x, w) in zip(r.x, r.w)
        push!(q, a * x, Q / x)
        push!(weight, 2 / π * w / (1 + x^2), 2 / π * w * (a / Q) / (1 + (a / Q * x)^2))
    end
    # Bound the log span of each panel even for extremely small k.
    npanels = ceil(Int, span / log(16))
    for panel = 1:npanels
        width = span / npanels
        for (x, w) in zip(r.x, r.w)
            y = width * (panel - 1 + x)
            h = exp(-y) # |k|/q
            push!(q, exp(log(a) + y))
            push!(weight, (2 / π) * w * width * h / (1 + h^2))
        end
    end
    return (q = q, w = weight)
end

function _denominator(pops, ky_thermal, k, omega, normal_rule, time_rule)
    D, dD = 1.0 + 0.0im, 0.0im
    for (q, w) in zip(normal_rule.q, normal_rule.w)
        e, de = _dielectric(pops, ky_thermal, q, k, omega, time_rule)
        iszero(e) && error("bulk zero on the surface integration path at q=$q, k=$k, ω=$omega")
        term = w / e
        D += term
        dD -= term * (de / e)
    end
    isfinite(D) && isfinite(dD) || error("nonfinite surface denominator at k=$k, ω=$omega")
    return D, dD
end

"""
    surface_denominator(f, k, omega; nq=64, nt=128)

Evaluate `1 + (2|k|/π) ∫ dq/[(q²+k²)ε(q,k,ω)]` for nonzero signed `k`.
`nq` is the order per normal-wave-number panel, `nt` the order per time integral.
For a refinement-checked positive-frequency pole connected to 1/√2, use `surface_pole`.
"""
function surface_denominator(f::MatchedFamily, k::Real, omega::Number; nq::Int = 64, nt::Int = 128)
    kv, z = _finite_k(k), _frequency(omega)
    return first(
        _denominator(_populations(f), kv * sqrt(1 - f.U^2), kv, z, _normal_rule(kv, nq), _rule(nt)),
    )
end

function _solve(pops, ky_thermal, k, nq, nt, maxiter)
    normal, time = _normal_rule(k, nq), _rule(nt)
    omega = complex(inv(sqrt(2.0))) # analytic cold vacuum interface, no fitted seed
    for i = 0:maxiter
        D, slope = _denominator(pops, ky_thermal, k, omega, normal, time)
        if abs(D) <= 5e-13
            real(omega) > 0 && imag(omega) > 0 ||
                error("root is not on the damped positive branch: ω=$omega")
            return (omega = omega, residual = abs(D))
        end
        i == maxiter && error("surface pole did not converge: k=$k, ω=$omega, |D|=$(abs(D))")
        iszero(slope) && error("zero Newton derivative at k=$k, ω=$omega")
        omega -= D / slope
    end
end

"""
    surface_pole(f, k; nq=32, nt=64, maxiter=20)

Solve the specular dispersion equation from the cold vacuum surface frequency, then solve
again with both quadrature orders doubled, independently from the same physical seed.
Return the fine `omega`, `residual` (absolute denominator), `coarse_omega`, `coarse_residual`
and `refinement` (absolute complex root change). Throw on unresolved residual or root
change > 2e-10 ωₚ or relative damping change > 1e-5. Intended for the small-|k|,
damped, positive-frequency branch, not a
pole census. Use `surface_denominator` to evaluate a residual at another resolution.
"""
function surface_pole(f::MatchedFamily, k::Real; nq::Int = 32, nt::Int = 64, maxiter::Int = 20)
    kv = _finite_k(k)
    maxiter > 0 || throw(ArgumentError("maxiter must be positive"))
    pops = _populations(f)
    ky_thermal = kv * sqrt(1 - f.U^2)
    coarse = _solve(pops, ky_thermal, kv, nq, nt, maxiter)
    fine = _solve(pops, ky_thermal, kv, 2nq, 2nt, maxiter)
    delta = fine.omega - coarse.omega
    refinement = abs(delta)
    refinement <= 2e-10 && abs(imag(delta)) <= 1e-5 * imag(fine.omega) ||
        error("surface quadrature unresolved at k=$kv: Δω=$delta, Γ=$(imag(fine.omega))")
    return (
        omega = fine.omega,
        residual = fine.residual,
        coarse_omega = coarse.omega,
        coarse_residual = coarse.residual,
        refinement = refinement,
    )
end

"""
    damping_contrast(omega_plus, omega_minus)

Signed and absolute Γ₊−Γ₋, Γ₊/Γ₋, and the signed percent relative to Γ₋. Both poles
must have positive-frequency, positive damping in the exp(+iωt) convention.
"""
function damping_contrast(omega_plus::Number, omega_minus::Number)
    zp, zm = _frequency(omega_plus), _frequency(omega_minus)
    all(z -> real(z) > 0 && imag(z) > 0, (zp, zm)) ||
        throw(ArgumentError("need positive-frequency damped poles"))
    gp, gm = imag(zp), imag(zm)
    diff = gp - gm
    ratio, percent = gp / gm, 100 * (diff / gm)
    isfinite(ratio) && ratio > 0 && isfinite(percent) ||
        throw(ArgumentError("damping contrast not representable in Float64"))
    return (signed = diff, magnitude = abs(diff), ratio = ratio, percent = percent)
end

end # module TPSSurface
