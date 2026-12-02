"""
Nonretarded electrostatic surface response for a prescribed reflecting layer, in
units of v₀, ωₚ. The perturbation is exp[i(ωt − ky)]; damping is positive Im ω.
The external confining charges do not participate in the perturbation.
"""
module TPSSurfaceLayer

using ..TPSSurface: MatchedFamily, _populations, _rule
using LinearAlgebra

export equilibrium, sheet_current, reflected_position, build_layer, layer_pole

function _geometry(x::Real, ell::Real)
    x, ell = Float64(x), Float64(ell)
    isfinite(x) && isfinite(ell) && ell >= 0 || throw(ArgumentError("invalid position/width"))
    ell == 0 && x < 0 && throw(DomainError(x, "specular plasma occupies x ≥ 0"))
    return x, ell
end

"""Potential energy, Gaussian component densities, total density and tangential **particle flux**."""
function equilibrium(f::MatchedFamily, x::Real, ell::Real)
    x, ell = _geometry(x, ell)
    V = iszero(ell) ? 0.0 : exp(-x / ell)
    isfinite(V) || throw(DomainError(V, "unrepresentable barrier energy"))
    pops = _populations(f)
    components = [w * exp(-V / sn^2) for (w, _, sn) in pops]
    return (;
        V,
        components,
        density = sum(components),
        current = sum(n * p[2] for (n, p) in zip(components, pops)),
    )
end

"""Integral of the tangential particle flux on the whole line; the uniform bulk has zero flux."""
function sheet_current(f::MatchedFamily, ell::Real)
    _, ell = _geometry(0, ell)
    # ∫(exp(-V/T) − exp(-V)) dV/V = log(T). The common exp(-V) term cancels.
    return ell * sum(w * u * log(sn^2) for (w, u, sn) in _populations(f))
end

# Unperturbed normal orbit: x = x_turn + 2ℓ log(cosh(η)), v = sqrt(2E) tanh(η).
# Store the turning point and the rapidity in length units once for all time nodes.
struct _SpecularOrbit
    x::Float64
    v::Float64
end

struct _Orbit
    turn::Float64
    phase::Float64
    speed::Float64
end

function _orbit(x, v, ell)
    ell == 0 && return _SpecularOrbit(x, v)
    logV = -x / ell
    isfinite(logV) || throw(DomainError(logV, "unrepresentable log barrier energy"))
    lk = 2 * log(abs(v)) - log(2.0)
    le = max(lk, logV) + log1p(exp(-abs(lk - logV)))
    speed = exp((log(2.0) + le) / 2)
    # asinh(exp(a)), including V rounded to zero and v=0. No free-flight switch.
    a = (lk - logV) / 2
    eta = a >= 0 ? a + log1p(sqrt(1 + exp(-2a))) : asinh(exp(a))
    r = _Orbit(-ell * le, copysign(2ell * eta, v), speed)
    all(isfinite, (r.turn, r.phase, r.speed)) || throw(DomainError(x, "unrepresentable orbit"))
    return r
end

@inline _past(r::_SpecularOrbit, t, ell) = abs(muladd(-r.v, t, r.x))

@inline function _past(r::_Orbit, t, ell)
    d = abs(muladd(-r.speed, t, r.phase))
    return r.turn + (d + 2ell * (log1p(exp(-d / ell)) - log(2.0)))
end

"""Exact x(−τ) for V = exp(−x/ℓ); ℓ=0 uses specular reflection, not a small positive ℓ."""
function reflected_position(x::Real, v::Real, t::Real, ell::Real)
    x, ell = _geometry(x, ell)
    v, t = Float64(v), Float64(t)
    isfinite(v) && isfinite(t) && t >= 0 || throw(ArgumentError("invalid velocity/lookback time"))
    y = _past(_orbit(x, v, ell), t, ell)
    isfinite(y) || throw(DomainError(y, "unrepresentable reflected position"))
    return y
end

include("tps_surface_layer/splines.jl")
include("tps_surface_layer/grid.jl")
include("tps_surface_layer/response.jl")

end # module
