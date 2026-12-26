# shock.jl — independent coplanar MHD Rankine–Hugoniot solver (§19.1).
#
# Shock frame, normal = x, coplanar (B,u in the x–y plane). Given the upstream
# state and adiabatic index γ, solve for the downstream state across the shock.
# Construction: parametrize by compression X = ρ₂/ρ₁; mass, induction,
# tangential-momentum, and normal-momentum jumps give the downstream state
# algebraically. The energy jump determines X, with a separate treatment at
# the Alfvén point. The solver returns the state and normalized residuals of
# all six conservation laws — independent of the time-domain solver, so it can
# serve as a verification oracle.

"Coplanar MHD state in the shock frame: density, normal/tangential velocity, pressure, normal/tangential B."
struct MHDState{T}
    ρ::T
    ux::T
    uy::T
    p::T
    Bn::T
    Bt::T
end

function _require_valid_gamma(γ::Real, ::Type{T}) where {T}
    γT = T(γ)
    isfinite(γT) && γT > one(T) || throw(ArgumentError("γ must be finite and > 1"))
    return γT
end

function _require_valid_rh_inputs(up::MHDState{T}, μ0::Real) where {T}
    μ = T(μ0)
    isfinite(μ) && μ > zero(T) || throw(ArgumentError("μ0 must be finite and positive"))
    isfinite(up.ρ) && up.ρ > zero(T) ||
        throw(ArgumentError("upstream density must be finite and positive"))
    isfinite(up.ux) && up.ux > zero(T) ||
        throw(ArgumentError("upstream normal velocity must be finite and > 0 (shock frame)"))
    isfinite(up.uy) || throw(ArgumentError("upstream tangential velocity must be finite"))
    isfinite(up.p) && up.p >= zero(T) ||
        throw(ArgumentError("upstream pressure must be finite and non-negative"))
    isfinite(up.Bn) || throw(ArgumentError("upstream normal magnetic field must be finite"))
    isfinite(up.Bt) || throw(ArgumentError("upstream tangential magnetic field must be finite"))
    return μ
end

# closed-form downstream state for a trial compression X (exact for mass,
# induction, tangential & normal momentum)
function _downstream(up::MHDState{T}, X::T, μ0::T) where {T}
    G = up.ρ * up.ux                      # mass flux ρuₓ (conserved)
    a = up.Bn^2 / (μ0 * G)                # = v_Ax²/uₓ  (0 for a perpendicular/hydro shock)
    ρ2 = X * up.ρ
    u2x = up.ux / X
    B2t = up.Bt * (a - up.ux) / (a - up.ux / X)
    u2y = up.uy + up.Bn * (B2t - up.Bt) / (μ0 * G)
    p2 = up.p + up.ρ * up.ux^2 * (one(T) - one(T) / X) + (up.Bt^2 - B2t^2) / (2μ0)
    return MHDState{T}(ρ2, u2x, u2y, p2, up.Bn, B2t)
end

# normal energy flux F_E,n
function _energy_flux(s::MHDState{T}, γ::T, μ0::T) where {T}
    u2 = s.ux^2 + s.uy^2
    B2 = s.Bn^2 + s.Bt^2
    uB = s.ux * s.Bn + s.uy * s.Bt
    return s.ux * (T(0.5) * s.ρ * u2 + γ / (γ - one(T)) * s.p + B2 / μ0) - uB * s.Bn / μ0
end

# the six conservation-law normal fluxes (mass, Bn, induction, mom_n, mom_t, energy)
function _fluxes(s::MHDState{T}, γ::T, μ0::T) where {T}
    return (
        mass = s.ρ * s.ux,
        Bn = s.Bn,
        induction = s.ux * s.Bt - s.uy * s.Bn,
        mom_n = s.ρ * s.ux^2 + s.p + (s.Bt^2 - s.Bn^2) / (2μ0),
        mom_t = s.ρ * s.ux * s.uy - s.Bn * s.Bt / μ0,
        energy = _energy_flux(s, γ, μ0),
    )
end

# absolute-magnitude scales (Σ|term|) of the six normal fluxes — the residual
# denominators. A flux can vanish by cancellation while its terms are O(1)
# (e.g. the induction and tangential-momentum fluxes across a switch-on shock),
# so a meaningful relative residual must be measured against the constituent
# term magnitude, not against the (near-zero) flux value itself.
function _flux_scales(s::MHDState{T}, γ::T, μ0::T) where {T}
    u2 = s.ux^2 + s.uy^2
    B2 = s.Bn^2 + s.Bt^2
    return (
        mass = abs(s.ρ * s.ux),
        Bn = abs(s.Bn),
        induction = abs(s.ux * s.Bt) + abs(s.uy * s.Bn),
        mom_n = abs(s.ρ * s.ux^2) + abs(s.p) + B2 / (2μ0),
        mom_t = abs(s.ρ * s.ux * s.uy) + abs(s.Bn * s.Bt) / μ0,
        energy = abs(s.ux) * (T(0.5) * s.ρ * u2 + γ / (γ - one(T)) * abs(s.p) + B2 / μ0) +
                 abs((s.ux * s.Bn + s.uy * s.Bt) * s.Bn) / μ0,
    )
end

# normalized residuals of the six conservation laws across the up → down jump:
# |F₂ − F₁| over the largest constituent-term magnitude of that flux on either
# side (≥ |F| by the triangle inequality, so never stricter than the plain
# |F|-normalized residual, and still meaningful for cancelling fluxes).
function _rh_residuals(up::MHDState{T}, down::MHDState{T}, γ::T, μ0::T) where {T}
    Fup = _fluxes(up, γ, μ0)
    Fdn = _fluxes(down, γ, μ0)
    Sup = _flux_scales(up, γ, μ0)
    Sdn = _flux_scales(down, γ, μ0)
    scale(name) = max(getfield(Sup, name), getfield(Sdn, name), eps(T))
    return (
        mass = abs(Fdn.mass - Fup.mass) / scale(:mass),
        Bn = abs(Fdn.Bn - Fup.Bn) / scale(:Bn),
        induction = abs(Fdn.induction - Fup.induction) / scale(:induction),
        mom_n = abs(Fdn.mom_n - Fup.mom_n) / scale(:mom_n),
        mom_t = abs(Fdn.mom_t - Fup.mom_t) / scale(:mom_t),
        energy = abs(Fdn.energy - Fup.energy) / scale(:energy),
    )
end

# Bt₁ = 0 bifurcation (switch-on shock). For a field-aligned upstream the
# induction + tangential-momentum jumps factor as Bt₂·(u₂ₓ − Bn²/(μ0 G)) = 0:
# besides the gasdynamic family (Bt₂ = 0, any X) there is an isolated branch
# pinned at u₂ₓ = Bn²/(μ0 G), i.e. X = u₁ₓ/u₂ₓ = M_An² (downstream exactly
# Alfvénic, M_An₂ = 1), where the energy jump closes in closed form:
#   Bt₂² = 2μ0(γ−1)·(u₁ₓ−u₂ₓ)/u₂ₓ · [γ/(γ−1)·(G·u₂ₓ − p₁) − G·(u₁ₓ+u₂ₓ)/2],
#   u₂y = u₁y + Bn·Bt₂/(μ0 G),   p₂ = p₁ + G·(u₁ₓ−u₂ₓ) − Bt₂²/(2μ0).
# Bt₂² > 0 delimits the switch-on window (1 < M_An² < (γ+1)/(γ−1) as β → 0).
# Sign convention: Bt₂ ≥ 0 — the jump conditions fix only Bt₂²; the switch-on
# tangential field direction is arbitrary. Returns `nothing` when the upstream
# is not (near-)field-aligned or the window is empty.
function _switch_on_downstream(up::MHDState{T}, γ::T, μ0::T) where {T}
    Bscale = max(abs(up.Bn), sqrt(μ0 * up.ρ) * up.ux)
    abs(up.Bt) <= 4 * eps(T) * Bscale || return nothing
    up.Bn == 0 && return nothing
    G = up.ρ * up.ux
    u2x = up.Bn^2 / (μ0 * G)
    X = up.ux / u2x                                    # = M_An²
    isfinite(X) && X > one(T) || return nothing
    Bt2sq =
        2μ0 * (γ - one(T)) * (up.ux - u2x) / u2x *
        (γ / (γ - one(T)) * (G * u2x - up.p) - G * (up.ux + u2x) / 2)
    Bt2sq > zero(T) || return nothing
    Bt2 = sqrt(Bt2sq)
    p2 = up.p + G * (up.ux - u2x) - Bt2sq / (2μ0)
    p2 > zero(T) || return nothing
    u2y = up.uy + up.Bn * Bt2 / (μ0 * G)
    return MHDState{T}(X * up.ρ, u2x, u2y, p2, up.Bn, Bt2), X
end

# Bisect a sign change of `R` between `a` and `b` down to neighbouring numbers. Close to
# the Alfvén point the energy flux varies steeply, so a wider bracket would leave a
# residual far above rounding.
function _bisect_compression(R, a::T, b::T, Ra::T) where {T}
    while true
        m = (a + b) / 2
        a < m < b || return m
        Rm = R(m)
        Rm == 0 && return m
        sign(Rm) == sign(Ra) ? (a = m) : (b = m)
    end
end

_rh_branch(up, down, X, γ, μ) = (; X, down, residuals = _rh_residuals(up, down, γ, μ))

# Visit candidates in order of increasing compression. With no output vector
# the first branch is returned immediately for the single-state solver.

# At Bt₁ = 0 the gasdynamic branch has Bt₂ = 0, including at the
# downstream Alfvén point where eliminating Bt₂ would give 0/0.
function _aligned_rh!(branches, up::MHDState{T}, γ::T, μ::T) where {T}
    so = _switch_on_downstream(up, γ, μ)
    if so !== nothing
        down, X = so
        # In this window X = M_An² lies below the gasdynamic compression.
        branch = _rh_branch(up, down, X, γ, μ)
        isnothing(branches) && return branch
        push!(branches, branch)
    end
    ram = up.ρ * up.ux^2
    if ram > γ * up.p
        X = (γ + one(T)) / ((γ - one(T)) + 2γ * (up.p / ram))
        X > one(T) || return nothing
        p2 = up.p + ram * (one(T) - inv(X))
        down = MHDState(X * up.ρ, up.ux / X, up.uy, p2, up.Bn, zero(T))
        branch = _rh_branch(up, down, X, γ, μ)
        isnothing(branches) && return branch
        push!(branches, branch)
    end
    return nothing
end

# An oblique shock can have two compressions arbitrarily close to the
# downstream Alfvén point. A scan in X can step across both and the pole.
# In ram pressure units let a = 1/M_An², b = Bt₁²/(μρ₁u₁²) and p = p₁/(ρ₁u₁²).
# Write r = u₂/u₁ = 1/X and z = r - a, so Bt₂ = Bt₁(1-a)/z. Multiplying
# the energy jump by z² and factoring out the trivial (1-r) gives a cubic.
# Solve on its monotone intervals and retain z directly when computing Bt₂.
function _oblique_rh!(branches, up::MHDState{T}, γ::T, μ::T, a::T) where {T}
    ram = up.ρ * up.ux^2
    b, p = up.Bt^2 / (μ * ram), up.p / ram
    k = one(T) - a
    c3 = γ + one(T)
    c2 = c3 * a - (γ - one(T)) - 2γ * p - γ * b
    tilt = a + (2 - γ) * k
    c1 = -b * tilt
    c0 = -b * a * k
    # Bt₁ can be representable even when its square underflows. In that
    # limit evaluate P divided by a positive scale squared to keep its sign.
    scale_terms = k > 0 && abs(c0) < floatmin(T)
    function P(z)
        if scale_terms
            scale = max(abs(z), abs(up.Bt))
            return (z / scale)^2 * muladd(c3, z, c2) -
                   (up.Bt / scale)^2 * muladd(tilt, z, a * k) / (μ * ram)
        end
        return muladd(muladd(muladd(c3, z, c2), z, c1), z, c0)
    end

    # 0 < r < 1. The two stationary points solve 3c₃ z² + 2c₂ z + c₁ = 0.
    D = muladd(-3c3, c1, c2^2)
    low = high = -a
    if D > 0
        q = -c2 - copysign(sqrt(D), c2)
        low, high = minmax(clamp(q / (3c3), -a, k), clamp(c1 / q, -a, k))
    end
    edges = (k, high, low, -a)
    for i = 2:length(edges)
        l, h = edges[i], edges[i-1]
        l < h || continue
        fl, fh = P(l), P(h)
        z = if fh == 0 && h < k
            h
        elseif fl != 0 && fh != 0 && sign(fl) != sign(fh)
            _bisect_compression(P, l, h, fl)
        else
            continue
        end
        r = a + z
        0 < r < 1 && !iszero(z) || continue
        Bt = (up.Bt / z) * k
        uy = up.uy + up.Bn * (Bt - up.Bt) / (μ * up.ρ * up.ux)
        p2 = up.p + ram * (one(T) - r) + (up.Bt^2 - Bt^2) / (2μ)
        down = MHDState(up.ρ / r, up.ux * r, uy, p2, up.Bn, Bt)
        branch = _rh_branch(up, down, inv(r), γ, μ)
        isnothing(branches) && return branch
        push!(branches, branch)
    end
    return nothing
end

function _rh_candidates!(branches, up::MHDState{T}, γ::T, μ::T, nscan::Int) where {T}
    iszero(up.Bt) && return _aligned_rh!(branches, up, γ, μ)
    ram = up.ρ * up.ux^2
    a = up.Bn^2 / (μ * ram)
    0 < a <= 1 && return _oblique_rh!(branches, up, γ, μ, a)

    # Perpendicular and sub-Alfvénic states have no pole inside the scan.
    # A compressive branch needs positive reduced energy residual at r = 1.
    b, p = up.Bt^2 / (μ * ram), up.p / ram
    one(T) - γ * p > b / (one(T) - a) || return nothing
    function reduced(r)
        h = (γ + one(T)) * r - (γ - one(T))
        return h - 2γ * p - b * (r * (γ * r + 2 - γ) - a * h) / (r - a)^2
    end
    Fup = _fluxes(up, γ, μ)
    R(X) = _energy_flux(_downstream(up, X, μ), γ, μ) - Fup.energy
    Xmax = (γ + one(T)) / (γ - one(T))
    lo = one(T) + T(1e-7)
    hi = Xmax - T(1e-9)
    Rprev = R(lo)
    Xprev = lo
    for i = 1:nscan
        Xc = lo + (hi - lo) * i / nscan
        Rc = R(Xc)
        if Rprev != 0 && isfinite(Rprev) && isfinite(Rc) && sign(Rc) != sign(Rprev)
            Xs = _bisect_compression(R, Xprev, Xc, Rprev)
            # Near X = 1, rounding of the two fluxes can mimic a second
            # zero. Check the residual with (1-r) removed before accepting.
            abs(reduced(inv(Xs))) <= 8eps(T) * (γ + one(T)) || break
            down = _downstream(up, Xs, μ)
            branch = _rh_branch(up, down, Xs, γ, μ)
            isnothing(branches) && return branch
            push!(branches, branch)
            return nothing
        end
        Rprev = Rc
        Xprev = Xc
    end

    # A cold or weak shock may lie between the scan and either endpoint.
    # Bracket on the full interval after dividing out the trivial (1-r).
    # Here r-a stays nonzero and the reduced residual at r_min is negative.
    rmin = (γ - one(T)) / (γ + one(T))
    r = _bisect_compression(reduced, rmin, one(T), -one(T))
    r < one(T) || return nothing
    X = inv(r)
    branch = _rh_branch(up, _downstream(up, X, μ), X, γ, μ)
    isnothing(branches) && return branch
    push!(branches, branch)
    return nothing
end

"""
    rankine_hugoniot(up::MHDState, γ; μ0=1.0) -> (down, X, residuals)

Solve the coplanar MHD jump conditions for the least compressive downstream
state with `X = ρ₂/ρ₁ > 1`. Returns the downstream `MHDState`, the compression
and the normalized residuals of the six fluxes. When no shock is found,
`X = 1` and `down` is exactly the upstream state.

For a field-aligned upstream (`Bt = 0`) inside the switch-on window, the
gasdynamic branch crosses the Alfvén point. The evolutionary switch-on
solution has lower compression `X = M_An²` with `Bt₂ ≥ 0` by convention.
"""
function rankine_hugoniot(up::MHDState{T}, γ::Real; μ0::Real = 1.0) where {T}
    γT = _require_valid_gamma(γ, T)
    μ = _require_valid_rh_inputs(up, μ0)
    result = _rh_candidates!(nothing, up, γT, μ, 512)
    isnothing(result) && (result = _rh_branch(up, up, one(T), γT, μ))
    return (; result.down, result.X, result.residuals)
end

"""
    rh_branches(up, γ; μ0=1.0, nscan=2000) -> Vector{<:NamedTuple}

Return the compressive Rankine–Hugoniot solutions sorted by increasing
compression. Each entry gives `(; X, down, residuals)`. Field-aligned
states use the gasdynamic and switch-on formulas. For oblique flows with
`M_An ≥ 1`, the solver brackets the roots of the reduced energy cubic between
its stationary points, resolving close branches on either side of the
Alfvén point. For perpendicular and sub-Alfvénic flows, `nscan` controls
the uniform compression scan followed by bisection. If this misses a root
at either limit, the reduced energy jump is solved over the full interval.
"""
function rh_branches(up::MHDState{T}, γ::Real; μ0::Real = 1.0, nscan::Int = 2000) where {T}
    γT = _require_valid_gamma(γ, T)
    μ = _require_valid_rh_inputs(up, μ0)
    nscan >= 1 || throw(ArgumentError("nscan must be positive"))
    branches = NamedTuple[]
    _rh_candidates!(branches, up, γT, μ, nscan)
    return branches
end
