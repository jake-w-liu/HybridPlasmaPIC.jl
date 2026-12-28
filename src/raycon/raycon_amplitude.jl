# raycon_amplitude.jl — WKB amplitude transport along rays: focusing tensor,
# log-amplitude, eikonal phase, Maslov/caustic k-space switching, and
# collisionless damping with per-species power deposition.
#
# This completes the layer upstream RAYCON ships DISABLED (the 'Amp' RHS call
# is commented out in trajectory.m), so unlike the ray/conversion layers it is
# verified against constructed oracles rather than the MATLAB original:
#
#   * the focusing tensor obeys the WKB Riccati equation driven by the SAME
#     phase-space Hessian dU_mat as the 20-dim symplectic tangent map, and the
#     exact relation  W(σ) = (S_kx + S_kk·W₀)·(S_xx + S_xk·W₀)⁻¹,
#     lnE²(σ) = lnE²₀ − ln|det(S_xx + S_xk·W₀)|  is enforced in the tests
#     (valid in the full inhomogeneous field, through caustics);
#   * the damping layer implements upstream's draft formulas (fundamental and
#     second-harmonic cyclotron, Landau/TTMP) with the time-direction sign
#     fixed via ∂U/∂ω. The ray tube's power falls only by damping, whereas
#     lnE² also follows focusing and the Maslov transforms. Deposition is the
#     power decrement, so it never exceeds the launched power.
#
# Transport equations in the ray parameter σ (U dimensionless, ẋ = ∂U/∂k,
# k̇ = −∂U/∂x; blocks of dU_mat: A = U_xx, B = U_xk, C = U_kk over (r,z|kr,kz)):
#
#   x-space:  Ẇ  = −(A + B·W + W·Bᵀ + W·C·W),     d lnE²/dσ = −(tr B + tr(C·W))
#   k-space:  Ẇ̃  = +(C + Bᵀ·W̃ + W̃·B + W̃·A·W̃),   d lnE²/dσ = +(tr B + tr(A·W̃))
#   phase:    dΘ/dσ = k·∂U/∂k + kφ·∂U/∂kφ   (x-space)
#             dΘ̃/dσ = x·∂U/∂x + kφ·∂U/∂kφ   (k-space; upstream drops the kφ
#                                            term there — fixed, see notes)
#
# Maslov transform at caustics (port of ray.m 'caustic_list'): W ← W⁻¹ with
# amplitude factor 2π/√|det W| (x→k) resp. 1/(2π√|det W̃|) (k→x), phase index
# ±(π/4)Σsign(eig W) and ∓x·k. Without a caustic between switches a
# round trip must preserve both the amplitude and the unwrapped phase.

"""
    AmplitudeTrace

Result of [`integrate_ray_amplitude`](@ref): ray parameter `sigma`, phase-space
trajectory `y` (4×N), focusing tensor components `W` (3×N: W11, W12, W22 — the
k-space form W̃ while `inkspace` is true), log-amplitude-squared `lnE2`,
log-power of the ray tube `lnP` (equal to `lnE2` at launch, then reduced only
by damping), eikonal phase `phase`, per-species deposited power `dep` (nspec×N,
in units where the launch carries `exp(lnE20)`), `inkspace` flags, number of Maslov transforms `nmaslov`, and
the stop `status` (as [`integrate_ray`](@ref), plus `:caustic_failure`, and
`:absorbed` when the Maslov limit is reached with less than `eps()` of the
power left).
"""
struct AmplitudeTrace
    sigma::Vector{Float64}
    y::Matrix{Float64}
    W::Matrix{Float64}
    lnE2::Vector{Float64}
    lnP::Vector{Float64}
    phase::Vector{Float64}
    dep::Matrix{Float64}
    inkspace::Vector{Bool}
    nmaslov::Int
    status::Symbol
end

# per-species damping rates γ_s/ω (dimensionless; upstream dispertok 'Amp'
# lines 864-887: fundamental + 2nd-harmonic cyclotron, Landau/TTMP; the
# anomalous-viscosity channel carries an explicit 0 coefficient upstream and
# is omitted). Cold species (T = 0) do not damp.
function _damping_rates(prob::RayconProblem, core, kn::Float64, kb::Float64, kp::Float64)
    st = core.st
    cnst = prob.cnst
    om = prob.omega
    ns = length(prob.amass)
    Q = zeros(ns)
    kp == 0.0 && return Q                     # k∥ = 0: no resonant interaction
    # 3-component polarization in the Stix basis: eigen pol extended by the
    # electrostatic component −(D13·e1 + D23·e2)/D33 for the 2×2 model
    pol = core.pol
    local En::ComplexF64, Eb::ComplexF64, Ep::ComplexF64
    if length(pol) == 3
        En, Eb, Ep = pol[1], pol[2], pol[3]
    else
        coom = cnst.c / om
        Nn = coom * kn
        Nb = coom * kb
        Np = coom * kp
        D13 = -Nn * Np
        D23 = -Nb * Np
        D33 = Nn^2 + Nb^2 - st.P
        En, Eb = pol[1], pol[2]
        Ep = -(D13 * En + D23 * Eb) / D33
    end
    iomBp = im * (kn * Eb - kb * En)
    TTMP2 = abs2(iomBp)
    for s = 1:ns
        Ts = st.T[s]
        Ts > 0 && !iszero(prob.acharge[s]) || continue
        vth2 = 2000 * Ts * cnst.e / (prob.amass[s] * cnst.mp)
        vth = sqrt(vth2)
        omc = st.omc[s]
        kvt = abs(kp) * vth
        argp0 = om / kvt
        argm1 = (om - omc) / kvt
        argm2 = (om - 2 * omc) / kvt
        lrmr2 = vth2 / omc^2
        f1 = 2 * om * omc / (kp * vth2)
        land2 = abs2(f1 * Ep - iomBp)
        Em1 = En - im * Eb
        Em2 = (im * kn + kb) * Em1
        Qresn =
            exp(-argm1^2) * abs2(Em1) +
            lrmr2 * exp(-argm2^2) * abs2(Em2) +
            lrmr2 * exp(-argp0^2) * (TTMP2 + land2)
        Q[s] = sqrt(π) / (om * abs(kp)) * st.omp2[s] / vth * Qresn
    end
    return Q
end

# Both DP formulas can miss the same narrow Gaussian. On a crossing
# require each endpoint to lie within one local Doppler width. Reuse
# the accepted and final-stage plasma samples without another solve.
const _DampingSample =
    @NamedTuple{omc::Vector{Float64}, T::Vector{Float64}, kp::Float64, dlnB::Float64}

function _unresolved_resonance(prob, before, after, h)
    iszero(before.kp) && iszero(after.kp) && return false
    for s in eachindex(prob.amass)
        prob.acharge[s] > 0 && prob.n0[s] > 0 && before.T[s] > 0 && after.T[s] > 0 || continue
        for harmonic = 1:2
            a = prob.omega - harmonic * before.omc[s]
            b = prob.omega - harmonic * after.omc[s]
            same_side = a > 0 && b > 0 || a < 0 && b < 0
            if same_side
                # A ray can graze a resonance or cross it twice. Look for
                # a reversal in dB/dσ directed toward that resonance.
                sign(a) * before.dlnB > 0 && sign(b) * after.dlnB < 0 || continue
            end
            mass = prob.amass[s] * prob.cnst.mp
            left = abs(before.kp) * sqrt(2000 * before.T[s] * prob.cnst.e / mass)
            right = abs(after.kp) * sqrt(2000 * after.T[s] * prob.cnst.e / mass)
            if same_side
                # Estimate the frequency excursion from the two slopes.
                # Subdivide a nearby turn until changes are on the scale
                # of the Doppler width. Seven widths put a Gaussian below eps().
                width = max(left, right)
                swing =
                    h *
                    harmonic *
                    max(abs(before.omc[s] * before.dlnB), abs(after.omc[s] * after.dlnB))
                swing > width && min(abs(a), abs(b)) <= swing + 7width && return true
            elseif abs(a) > left || abs(b) > right
                return true
            end
        end
    end
    return false
end

# amplitude RHS: extended state (x(4), W(3), lnE2, phase, dep(nspec), lnP)
function _amp_rhs(
    prob::RayconProblem,
    u::Vector{Float64},
    inkspace::Bool,
    damping::Bool,
    sample = nothing,
)
    core = _disp_core(prob, u[1], u[2], u[3], u[4]; need1st = true, need2nd = true)
    dU = core.dU_vec
    H = core.dU_mat
    A = H[1:2, 1:2]
    B = H[1:2, 3:4]
    C = H[3:4, 3:4]
    W = [u[5] u[6]; u[6] u[7]]
    du = zeros(length(u))
    du[1] = dU[4]
    du[2] = dU[5]
    du[3] = -dU[2]
    du[4] = -dU[3]
    if inkspace
        dW = C .+ transpose(B) * W .+ W * B .+ W * A * W
        dlnE2 = tr(B) + tr(A * W)
        dphase = u[1] * dU[2] + u[2] * dU[3] + prob.kphi * core.dUdkf
    else
        dW = -(A .+ B * W .+ W * transpose(B) .+ W * C * W)
        dlnE2 = -(tr(B) + tr(C * W))
        dphase = u[3] * dU[4] + u[4] * dU[5] + prob.kphi * core.dUdkf
    end
    du[5] = dW[1, 1]
    du[6] = 0.5 * (dW[1, 2] + dW[2, 1])
    du[7] = dW[2, 2]
    du[8] = dlnE2
    du[9] = dphase
    if damping
        g = core.geo
        kn = u[3] * g.ener + prob.kphi * g.enef + u[4] * g.enez
        kb = u[3] * g.eber + prob.kphi * g.ebef + u[4] * g.ebez
        kp = u[3] * g.eper + prob.kphi * g.epef + u[4] * g.epez
        if sample !== nothing
            ds = g.dsdr * du[1] + g.dsdz * du[2]
            dt = g.dtdr * du[1] + g.dtdz * du[2]
            dlnB = (g.dbds * ds + g.dbdt * dt) / g.b
            sample[] = (; core.st.omc, core.st.T, kp, dlnB)
        end
        Q = _damping_rates(prob, core, kn, kb, kp)
        # dx/dσ = ∂U/∂k = −v_g·∂U/∂ω. Attenuation along the traced path
        # uses absolute elapsed time for either orientation. The temporal
        # rate −2γ (γ_s = ω·Q_s) maps to −2γ·|∂U/∂ω| per unit σ.
        absdt = abs(dU[1])
        du[end] = -2 * prob.omega * sum(Q) * absdt
        du[8] += du[end]
        # per-species deposition rate = the corresponding power decrement
        power = exp(u[end])
        for s = 1:length(Q)
            du[9+s] = 2 * prob.omega * Q[s] * power * absdt
        end
    end
    return du
end

# Replace one step's quadrature of the deposition rates by shares of the power
# the tube has lost since launch. The small reduction keeps the summed ledger
# at or below the launched power after its own rounding.
function _book_deposition!(unew, u, species, lnP0)
    launched = exp(lnP0)
    iszero(launched) && return unew
    lost = -expm1(min(0.0, unew[end] - lnP0)) * launched * (1 - 8 * eps())
    drop = max(0.0, lost - sum(view(u, species)))
    for i in species
        unew[i] = max(0.0, unew[i] - u[i])
    end
    weight = sum(view(unew, species))
    for i in species
        unew[i] = u[i] + (weight > 0 ? drop * (unew[i] / weight) : 0.0)
    end
    return unew
end

# The phase enters the adaptive error norm. Older feedback receipts can
# therefore have different samples even though the phase drives no forces.
const _legacy_maslov_replay = Base.ScopedValues.ScopedValue(false)
const _legacy_power_replay = Base.ScopedValues.ScopedValue(false)

# Maslov/Legendre transform at a caustic (port of ray.m 'caustic_list'):
# invert the focusing tensor, update amplitude and phase, toggle the space.
function _maslov!(u::Vector{Float64}, inkspace::Bool)
    W = [u[5] u[6]; u[6] u[7]]
    dW = det(W)
    abs(dW) > 0 || return (inkspace, false)
    Wi = inv(W)
    u[5] = Wi[1, 1]
    u[6] = 0.5 * (Wi[1, 2] + Wi[2, 1])
    u[7] = Wi[2, 2]
    idx = π / 4 * sum(sign, eigvals(Symmetric(W)))
    if inkspace
        # The k-space phase has Hessian -dx/dk. The stored inverse tensor
        # is +dx/dk, so the inverse Fourier integral has opposite signature.
        (_legacy_maslov_replay[] || _legacy_stix_replay[]) || (idx = -idx)
        f = 1 / (2π * sqrt(abs(dW)))          # k → x
        sgn = +1.0
    else
        f = 2π / sqrt(abs(dW))                # x → k
        sgn = -1.0
    end
    u[8] += log(f^2)
    u[9] += idx + sgn * (u[1] * u[3] + u[2] * u[4])
    return (!inkspace, true)
end

# Converted-ray focusing-tensor matching (port of dispertok.m 'Cnv' Amp block,
# lines 987-998): from the uncoupled-Hamiltonian gradients gdalf (incoming α
# branch, split as za = ∂/∂x, zb = ∂/∂k) and gdlam (outgoing λ branch,
# zc/zd), the outgoing Hessian is Slam = Slam0 + λ·Slam1 with λ fixed by
# matching the incoming curvature Salf. Degenerate geometry (zd ≈ 0 or a
# vanishing matching denominator) falls back to the incoming tensor.
function _slam_matching(
    Salf::AbstractMatrix{<:Real},
    gdalf::Vector{Float64},
    gdlam::Vector{Float64},
)
    za = gdalf[1:2]
    zb = gdalf[3:4]
    zc = gdlam[1:2]
    zd = gdlam[3:4]
    J2 = [0.0 1.0; -1.0 0.0]
    zdsq = dot(zd, zd)
    zdsq > 0 || return Matrix{Float64}(Salf)
    Slam0 = (dot(zc, zd) / zdsq^2) .* (zd * zd') .- (zc * zd' .+ zd * zc') ./ zdsq
    J2zd = J2 * zd
    Slam1 = J2zd * J2zd'
    zvc = J2 * (zc .+ Salf * zd)
    den = dot(zb, Slam1 * zvc)
    den != 0 || return Matrix{Float64}(Salf)
    λm = -dot(za .+ Slam0 * zb, zvc) / den
    return Slam0 .+ λm .* Slam1
end

"""
    antenna_focusing(prob, y) -> Matrix

Initial focusing tensor `W₀` for a wavefront aligned with the flux surfaces at
the launch point (port of `dispertok(...,'Ant')`): solves the 3×3 system for
`(∂²Θ/∂R², ∂²Θ/∂R∂Z, ∂²Θ/∂Z²)` from the flux-surface slope and the local ray
direction. Ill-defined where the surface tangent is vertical (`∂s/∂Z = 0`,
e.g. exactly on the midplane) — launch slightly off `theta = 0`.
"""
function antenna_focusing(prob::RayconProblem, y::AbstractVector{<:Real})
    length(y) == 4 || throw(ArgumentError("state must be (r, z, kr, kz)"))
    core =
        _disp_core(prob, Float64(y[1]), Float64(y[2]), Float64(y[3]), Float64(y[4]); need1st = true)
    g = core.geo
    abs(g.dsdz) > 1e-12 * abs(g.dsdr) || throw(
        ArgumentError(
            "flux-surface-aligned wavefront is ill-defined here " *
            "(∂s/∂Z ≈ 0); launch slightly off the midplane",
        ),
    )
    dzdr = -g.dsdr / g.dsdz
    dU = core.dU_vec
    M = [1.0 2*dzdr dzdr^2; dU[4] dU[5] 0.0; 0.0 dU[4] dU[5]]
    rhs = [0.0, -dU[2], -dU[3]]
    w = M \ rhs
    return [w[1] w[2]; w[2] w[3]]
end

"""
    integrate_ray_amplitude(prob, y0, W0, sigma0, sigma_end;
                            lnE20=0.0, lnP0=lnE20, phase0=0.0, damping=true,
                            wmax_x=3000.0, wmax_k=0.01, max_maslov=8,
                            rtol=1e-6, atol=1e-7,
                            initial_step=_ray_initial_step(sigma0, sigma_end),
                            max_steps=200_000) -> AmplitudeTrace

Integrate one ray WITH amplitude transport: focusing tensor `W0` (2×2
symmetric, e.g. from [`antenna_focusing`](@ref) or `zeros(2,2)` for a locally
plane wavefront), log-amplitude², tube log-power and eikonal phase, per-species collisionless
damping/deposition, and automatic Maslov switching to the k-space
representation when `‖W‖ > wmax_x` (back when `‖W̃‖ > wmax_k`). If both
limits are exceeded after the launch step, choose the representation
with the smaller norm relative to its limit. The initial step follows
the same rule as [`integrate_ray`](@ref).
"""
function integrate_ray_amplitude(
    prob::RayconProblem,
    y0::AbstractVector{<:Real},
    W0::AbstractMatrix{<:Real},
    sigma0::Real,
    sigma_end::Real;
    lnE20::Real = 0.0,
    lnP0::Union{Nothing,Real} = nothing,
    phase0::Real = 0.0,
    damping::Bool = true,
    wmax_x::Real = 3000.0,
    wmax_k::Real = 0.01,
    max_maslov::Integer = 8,
    rtol::Real = 1e-6,
    atol::Real = 1e-7,
    initial_step::Real = _ray_initial_step(sigma0, sigma_end),
    max_steps::Integer = 200_000,
)
    length(y0) == 4 || throw(ArgumentError("state must be (r, z, kr, kz)"))
    (size(W0) == (2, 2) && isapprox(W0[1, 2], W0[2, 1]; atol = 1e-10 * (1 + abs(W0[1, 2])))) ||
        throw(ArgumentError("W0 must be a symmetric 2×2 focusing tensor"))
    all(isfinite, y0) && all(isfinite, W0) || throw(ArgumentError("initial state must be finite"))
    σ0 = Float64(sigma0)
    σe = Float64(sigma_end)
    isfinite(σ0) && isfinite(σe) && σe > σ0 ||
        throw(ArgumentError("sigma_end must exceed sigma0 with both finite in Float64"))
    (isfinite(rtol) && rtol > 0 && isfinite(atol) && atol > 0) ||
        throw(ArgumentError("rtol and atol must be positive"))
    (isfinite(wmax_x) && wmax_x > 0 && isfinite(wmax_k) && wmax_k > 0) ||
        throw(ArgumentError("caustic thresholds must be positive"))
    h = Float64(initial_step)
    (isfinite(h) && h > 0) || throw(ArgumentError("initial_step must be positive"))
    ns = length(prob.amass)
    nu = 10 + ns
    species = 10:(9+ns)

    u = zeros(nu)
    u[1:4] .= Float64.(y0)
    u[5] = W0[1, 1]
    u[6] = 0.5 * (W0[1, 2] + W0[2, 1])
    u[7] = W0[2, 2]
    u[8] = Float64(lnE20)
    u[9] = Float64(phase0)
    lnP0 = isnothing(lnP0) ? u[8] : Float64(lnP0)
    u[end] = lnP0
    _finite_amplitude_state(u) || throw(
        ArgumentError(
            "represented ray amplitude state must be finite, with -Inf admitted for zero amplitude",
        ),
    )
    inkspace = false
    nmaslov = 0

    σ = σ0
    sigmas = [σ]
    ys = u[1:4]
    Ws = u[5:7]
    lnE2s = [u[8]]
    lnPs = [u[end]]
    # Advance log(P/P0) and the deposited fractions. Adding each small
    # optical depth to a nonzero log(P0) can round away the entire loss.
    # The public log still rounds once to its absolute representation.
    # Replay of every older phase or Stix policy uses absolute power.
    legacy = _legacy_power_replay[] || _legacy_maslov_replay[] || _legacy_stix_replay[]
    old_switch = legacy || _legacy_monitors()
    relative = !legacy && damping && isfinite(lnP0) && !iszero(lnP0) && isfinite(exp(lnP0))
    relative && (u[end] = 0.0)
    initial_log = u[end]
    phases = [u[9]]
    deps = u[species]
    inks = [inkspace]
    status = :max_steps
    hmin = 16 * eps(max(abs(σ0), abs(σe)))

    sample = damping && !legacy && !_legacy_branches() ? Ref{_DampingSample}() : nothing
    local k1
    try
        k1 = _amp_rhs(prob, u, inkspace, damping, sample)
    catch e
        e isa DomainError && return _amplitude_trace(
            sigmas,
            ys,
            Ws,
            lnE2s,
            lnPs,
            phases,
            deps,
            inks,
            ns,
            0,
            :left_domain,
        )
        rethrow()
    end
    all(isfinite, k1) || return _amplitude_trace(
        sigmas,
        ys,
        Ws,
        lnE2s,
        lnPs,
        phases,
        deps,
        inks,
        ns,
        0,
        :nonfinite_rhs,
    )

    opening = sample === nothing ? nothing : sample[]
    ks = Vector{Vector{Float64}}(undef, 7)
    growth = 5.0
    for _ = 1:max_steps
        h = min(h, σe - σ)
        if h <= hmin
            status = σe - σ <= hmin ? :end_of_span : :step_underflow
            break
        end
        ks[1] = k1
        # `inkspace` changes in this loop, so the closure gets its present value.
        unew = let inkspace = inkspace
            _dp_step!(ks, v -> _amp_rhs(prob, v, inkspace, damping, sample), u, h)
        end
        if unew === nothing
            if h <= 5hmin || _dp_at_edge(k1, u, h, rtol, atol)
                status = :left_domain
                break
            end
            h /= 5
            growth = 1.0
            continue
        end
        err = _dp_error(ks, u, unew, h, rtol, atol)
        if !isfinite(err) || !_finite_amplitude_state(unew) || !all(isfinite, ks[7])
            h /= 5
            continue
        end
        if err > 1.0
            h *= max(0.2, 0.9 * err^(-0.2))
            continue
        end
        if sample !== nothing
            # A negative DP weight can turn a poorly sampled loss
            # into gain. Retry before updating either energy account.
            if unew[end] > u[end] || _unresolved_resonance(prob, opening, sample[], h)
                h /= 2
                growth = 1.0
                continue
            end
            opening = sample[]
        end
        σ += h
        u = _book_deposition!(unew, u, species, initial_log)
        k1 = ks[7]
        h *= min(growth, max(0.2, err > 0 ? 0.9 * err^(-0.2) : 5.0))
        growth = 5.0

        # An anisotropic front can exceed both limits at once. After the
        # launch step, switch only if this reduces the norm relative to its
        # limit. In 2D ‖inv(W)‖_F = ‖W‖_F / |det W|, so no trial inverse is
        # needed. A front launched beyond its limit keeps the initial switch.
        wnorm = sqrt(u[5]^2 + 2 * u[6]^2 + u[7]^2)
        limit, other = inkspace ? (wmax_k, wmax_x) : (wmax_x, wmax_k)
        switch = wnorm > limit
        if switch && !old_switch && (length(sigmas) > 1 || norm(W0) <= wmax_x)
            switch = abs(u[5] * u[7] - u[6]^2) > limit / other
        end
        at_limit = switch && nmaslov >= max_maslov
        if switch && !at_limit
            inkspace, ok = _maslov!(u, inkspace)
            if !ok
                status = :caustic_failure
                break
            end
            nmaslov += 1
            k1 = _amp_rhs(prob, u, inkspace, damping)  # FSAL invalid after transform
            if !_finite_amplitude_state(u) || !all(isfinite, k1)
                status = :nonfinite_rhs
                break
            end
        end

        push!(sigmas, σ)
        append!(ys, view(u, 1:4))
        append!(Ws, view(u, 5:7))
        push!(lnE2s, u[8])
        push!(lnPs, relative ? lnP0 + u[end] : u[end])
        push!(phases, u[9])
        append!(deps, view(u, species))
        push!(inks, inkspace)
        # The switch limit applies to the next representation. Keep the
        # accepted endpoint and its deposition in the current one.
        if at_limit
            status = u[end] <= initial_log + log(eps()) ? :absorbed : :caustic_failure
            break
        end
        if σ >= σe
            status = :end_of_span
            break
        end
    end
    relative && (deps .*= exp(lnP0))
    return _amplitude_trace(sigmas, ys, Ws, lnE2s, lnPs, phases, deps, inks, ns, nmaslov, status)
end

# A conversion branch with zero wave amplitude has logarithms -Inf. All
# physical coordinates, focusing, phases, deposited amounts and rates are finite.
_finite_amplitude_state(u) =
    all(i -> isfinite(u[i]) || (i in (8, lastindex(u)) && u[i] == -Inf), eachindex(u))

function _amplitude_trace(sigma, y, W, lnE2, lnP, phase, dep, inkspace, ns, nmaslov, status)
    n = length(sigma)
    return AmplitudeTrace(
        sigma,
        reshape(y, 4, n),
        reshape(W, 3, n),
        lnE2,
        lnP,
        phase,
        reshape(dep, ns, n),
        inkspace,
        nmaslov,
        status,
    )
end
