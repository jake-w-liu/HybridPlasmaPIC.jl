# shock_sim.jl — 1D perpendicular collisionless hybrid shock.
#
# Non-periodic shock normal x via the SBP-(2,1) derivative; reflecting wall at
# x=0 (the piston, in the downstream frame); held inflow at x=Lx. Perpendicular
# geometry (B0 = B0 ẑ ⟂ normal) collapses the field to a single dynamic Bz:
#
#   J = (0, −∂x Bz, 0)
#   E_x = −u_y Bz − Bz(∂x Bz)/n − ∂x p_e/n         (cross-shock field)
#   E_y =  u_x Bz                                   (motional)
#   ∂t Bz = −∂x(u_x Bz) + η ∂²Bz   + inflow SAT toward B0
#
# E is the force on the ions. The resistive field ηJ acts on the magnetic field only,
# because the friction between electrons and ions cancels its force on the ions.
#
# Flux-conservative ⇒ Bz/n is advected ⇒ across a steady shock Bz2/Bz1 = n2/n1
# (cross-checked vs `rankine_hugoniot`). Formulation + BCs cross-checked by an
# independent design review; stability (SBP central + inflow SAT + small η) was
# validated by a field-only static-pulse pre-test before adding particles.

# A step may fail after an exit or a reservoir draw. Reuse the candidate
# particles and a copy of the seven physical fields across calls.
mutable struct _PerpShockWork{T}
    particles::ParticleSet{1,T,Vector{T},Vector{T},Vector{T},Vector{UInt64},Vector{UInt32}}
    saved::NTuple{7,Vector{T}}
    rng::Union{Nothing,Random.Xoshiro,Random.MersenneTwister}
end

mutable struct PerpShock{T}
    s::SBP1D{T}
    x::Vector{T}                 # node coordinates
    Bz::Vector{T}                # the one dynamic field
    n::Vector{T}
    ux::Vector{T}
    uy::Vector{T}
    pe::Vector{T}
    Ex::Vector{T}
    Ey::Vector{T}
    Te::T
    γe::T
    η::T
    τ::T
    B0::T
    nfloor::T
    # workspaces
    wsum::Vector{T}
    mx::Vector{T}
    my::Vector{T}
    DBz::Vector{T}
    Dpe::Vector{T}
    Fb::Vector{T}
    DF::Vector{T}
    d2::Vector{T}
    k1::Vector{T}
    k2::Vector{T}
    k3::Vector{T}
    k4::Vector{T}
    tmp::Vector{T}
    closure::Symbol              # electron closure: :polytropic (pe=Te·n^γe) or :energy (Leroy eq 6)
    κe::T                        # electron heat diffusivity of the :energy closure
    work::_PerpShockWork{T}
end

"""
    PerpShock(N, Lx; Te, γe, η, τ, B0, nfloor, closure=:polytropic, κe=η)

Allocate a 1D perpendicular hybrid-shock field state on `N` SBP nodes over
`[0, Lx]`. `Te`/`γe` set the electron closure `p_e = Te·n^{γe}` (n0=1); `η` is
the resistive/numerical dissipation; `τ` the inflow SAT strength (≈ inflow
speed); `B0` the upstream field. With `closure=:energy` the electron pressure
follows its energy equation with Ohmic heating and the heat diffusivity `κe`.
"""
function PerpShock(
    N::Integer,
    Lx::T;
    Te = 0.5,
    γe = 5 / 3,
    η = 0.01,
    τ = 3.0,
    B0 = 1.0,
    nfloor = 1e-6,
    closure::Symbol = :polytropic,
    κe = η,
) where {T<:AbstractFloat}
    LxT = _require_finite_positive_real("Lx", Lx, T)
    TeT = _require_finite_nonnegative_real("Te", Te, T)
    γeT = _require_valid_gamma(γe, T)
    ηT = _require_finite_nonnegative_real("η", η, T)
    τT = _require_finite_real("τ", τ, T)
    B0T = _require_finite_real("B0", B0, T)
    nfloorT = _require_finite_positive_real("nfloor", nfloor, T)
    κeT = _require_finite_nonnegative_real("κe", κe, T)
    (closure === :polytropic || closure === :energy) ||
        throw(ArgumentError("closure must be :polytropic or :energy, got :$closure"))
    s = SBP1D(N, LxT)
    x = collect(range(zero(T), LxT; length = N))
    z() = zeros(T, N)
    PerpShock{T}(
        s,
        x,
        fill(B0T, N),
        z(),
        z(),
        z(),
        z(),
        z(),
        z(),
        TeT,
        γeT,
        ηT,
        τT,
        B0T,
        nfloorT,
        z(),
        z(),
        z(),
        z(),
        z(),
        z(),
        z(),
        z(),
        z(),
        z(),
        z(),
        z(),
        z(),
        closure,
        κeT,
        _PerpShockWork(ParticleSet{1,T}(0), ntuple(_ -> z(), 7), nothing),
    )
end

# Upstream particle injection at the inflow face (x=Lx). Without it the finite
# initial reservoir drifts to the wall and the upstream EMPTIES within a few
# Ω_ci⁻¹, so the shock cannot reach a sustained/quasi-stationary state (the field
# eventually collapses). Leroy et al. 1982 and Hellinger et al. 2002 both maintain
# a constant upstream flux n₁V₁; this reproduces that. Off by default so the
# validated transient SHK-002 behaviour is unchanged.
"""
    ShockInjector(rng; n0=1.0, drift, vthi, ut=(0,0), σt=vthi, weight, first_id=nothing)

Sustained flux-weighted upstream injection at the inflow face for [`step_shock!`].
`drift` is the inward (toward the wall) bulk speed (= the upstream drift `U0`),
`vthi` the normal thermal speed, `weight` the per-particle weight (use
[`shock_density_weight`](@ref) so the injected flux carries density `n0`). Carries
the flux accumulator and next-id counter across steps. By default the first
step reserves ids above the entire opening population, including any ions
that leave in that step. An explicit `first_id` must exceed those ids.
"""
mutable struct ShockInjector{T,R}
    rng::R
    n0::T
    drift::T
    vthi::T
    ut::NTuple{2,T}
    σt::T
    weight::T
    acc::Base.RefValue{Float64}
    nextid::Base.RefValue{UInt64}
end

function ShockInjector(
    rng::R;
    n0::Real = 1.0,
    drift::Real,
    vthi::Real,
    ut::NTuple{2,<:Real} = (0.0, 0.0),
    σt::Real = vthi,
    weight::Real,
    first_id::Union{Nothing,Integer} = nothing,
) where {R}
    T = float(promote_type(typeof(n0), typeof(drift), typeof(vthi), typeof(weight)))
    n0T = _require_finite_nonnegative_real("n0", n0, T)
    driftT = _require_finite_real("drift", drift, T)
    vthiT = _require_finite_nonnegative_real("vthi", vthi, T)
    σtT = _require_finite_nonnegative_real("σt", σt, T)
    wT = _require_finite_positive_real("weight", weight, T)
    if first_id !== nothing
        first_id >= 1 || throw(ArgumentError("first_id must be ≥ 1, got $first_id"))
        first_id <= typemax(UInt64) || throw(ArgumentError("first_id must fit in UInt64"))
    end
    return ShockInjector{T,R}(
        rng,
        n0T,
        driftT,
        vthiT,
        (_require_finite_real("ut[1]", ut[1], T), _require_finite_real("ut[2]", ut[2], T)),
        σtT,
        wT,
        Ref(0.0),
        Ref(UInt64(something(first_id, 0))), # zero until bound to the opening population
    )
end

function _shock_injection_cursor(inj::ShockInjector, ps)
    high = maximum(ps.id; init = UInt64(0))
    first = inj.nextid[]
    if iszero(first)
        high == typemax(UInt64) &&
            throw(ArgumentError("inject_face_1d!: particle id counter exhausted"))
        return high + UInt64(1)
    end
    first > high ||
        throw(ArgumentError("ShockInjector requires a next id above the opening particle ids"))
    return first
end

_shock_physical(sh::PerpShock) = (sh.Bz, sh.n, sh.ux, sh.uy, sh.pe, sh.Ex, sh.Ey)
_shock_arrays(sh::PerpShock) = (
    _shock_physical(sh)...,
    sh.wsum,
    sh.mx,
    sh.my,
    sh.DBz,
    sh.Dpe,
    sh.Fb,
    sh.DF,
    sh.d2,
    sh.k1,
    sh.k2,
    sh.k3,
    sh.k4,
    sh.tmp,
    sh.x,
    sh.s.H,
    sh.work.saved...,
)
_shock_dimensions(sh::PerpShock) = (sh.s.n,)
_shock_geometry(::PerpShock) = () # x and H already have the field dimensions.

# Particle storage is mutable even when its owner was validated at construction.
# Check it before the first unchecked gather, compacting write or moment clear.
function _validate_shock_storage(sh, ps)
    _check_particle_storage_axes(ps)
    arrays, dims = _shock_arrays(sh), _shock_dimensions(sh)
    for a in _shock_geometry(sh)
        _mightalias_particle_storage(a, ps) &&
            throw(ArgumentError("shock particles must not alias the grid or operator workspace"))
    end
    for (i, a) in enumerate(arrays)
        size(a) == dims || throw(DimensionMismatch("shock field dimensions differ"))
        _mightalias_particle_storage(a, ps) &&
            throw(ArgumentError("shock particles must not alias field storage"))
        for j = 1:(i-1)
            _particle_arrays_mightalias(a, arrays[j]) &&
                throw(ArgumentError("shock field arrays must not alias"))
        end
    end
    return nothing
end

function _validate_shock_push(sh, ps)
    _validate_shock_storage(sh, ps)
    _require_particle_ordinary_stores(ps, "shock")
    all(a -> a isa StridedVector && _particle_batch_injective(a), _particle_arrays(ps)) ||
        throw(ArgumentError("shock particles require injective strided vectors"))
    _particle_components_mightalias(ps) &&
        throw(ArgumentError("shock particle components must not alias"))
    return nothing
end

function _copy_shock_component!(to, from)
    length(to) == length(from) || resize!(to, length(from))
    return copyto!(to, from)
end

function _copy_shock_particles!(dst, src)
    foreach(_copy_shock_component!, dst.x, src.x)
    foreach(_copy_shock_component!, dst.v, src.v)
    _copy_shock_component!(dst.weight, src.weight)
    _copy_shock_component!(dst.id, src.id)
    _copy_shock_component!(dst.tag, src.tag)
    dst.q, dst.m = src.q, src.m
    return dst
end

# Keep the ordinary explicit push in place. For a fixed-size view an exit may
# require a resize, so determine the new count before writing to its owner.
function _shock_push_target(ps::ParticleSet{D,T}) where {D,T}
    all(a -> a isa Vector, _particle_arrays(ps)) && return ps
    return _copy_shock_particles!(ParticleSet{D,T}(0), ps)
end

function _publish_shock_push!(ps::ParticleSet{D,T}, trial::ParticleSet{D,T}) where {D,T}
    ps === trial && return ps
    _require_particle_resize_support(ps, nparticles(trial), "shock")
    return _copy_shock_particles!(ps, trial)
end

# Copying a reused trial stream is itself a write. Check both streams before
# that copy and before deposition clears the moment scratch.
function _check_shock_rng_storage(sh, ps, rng::Random.MersenneTwister)
    arrays = _shock_arrays(sh)
    overlaps(buffer) =
        _mightalias_particle_storage(buffer, ps) ||
        _mightalias_particle_storage(buffer, sh.work.particles) ||
        any(a -> _particle_arrays_mightalias(buffer, a), arrays)
    any(map(overlaps, _collisional_rng_buffers(rng))) &&
        throw(ArgumentError("shock RNG storage must be independent of fields and particles"))
    return nothing
end

function _shock_trial_rng!(sh::PerpShock, ps, rng)
    if rng isa Random.MersenneTwister
        _check_shock_rng_storage(sh, ps, rng)
        previous = sh.work.rng
        previous isa Random.MersenneTwister && _check_shock_rng_storage(sh, ps, previous)
    end
    return _shock_trial_rng!(sh.work, rng)
end

# The stdlib task-local stream copies to an Xoshiro. Other draw providers
# must supply an independent trial via copy and support copy! on acceptance.
function _shock_trial_rng!(work, rng)
    if rng isa Union{Random.Xoshiro,Random.TaskLocalRNG,Random.MersenneTwister}
        previous = work.rng
        if rng isa Random.MersenneTwister
            _validate_collisional_rng(rng)
            if previous isa Random.MersenneTwister
                _validate_collisional_rng(previous)
                a, b = _collisional_rng_buffers(rng), _collisional_rng_buffers(previous)
                # Map over these heterogeneous tuples to keep the check allocation free.
                any(map(u -> any(map(v -> _particle_arrays_mightalias(u, v), b)), a)) &&
                    throw(ArgumentError("shock RNG aliases its trial stream"))
                return copy!(previous, rng)
            end
        elseif previous isa Random.Xoshiro
            rng === previous && throw(ArgumentError("shock RNG aliases its trial stream"))
            return copy!(previous, rng)
        end
        return work.rng = copy(rng)
    end
    applicable(copy, rng) || throw(ArgumentError("shock source RNG requires independent copy"))
    trial = copy(rng)
    trial !== rng && applicable(copy!, rng, trial) ||
        throw(ArgumentError("shock source RNG requires independent copy and copy!"))
    return trial
end

function _shock_transaction!(advance!, sh, ps, stream, rng)
    _validate_shock_push(sh, ps)
    trial, saved = sh.work.particles, sh.work.saved
    _validate_shock_push(sh, trial)
    _particle_sets_mightalias(ps, trial, _particle_backing_mightalias) &&
        throw(ArgumentError("shock particles must not alias trial storage"))
    _copy_shock_particles!(trial, ps)
    fields = _shock_physical(sh)
    foreach(copyto!, saved, fields)
    try
        result = advance!(trial)
        all(a -> all(isfinite, a), fields) || throw(DomainError(:shock, "nonfinite shock field"))
        _require_particle_resize_support(ps, nparticles(trial), "shock")
        stream === nothing || copy!(stream, rng)
        _copy_shock_particles!(ps, trial)
        return result
    catch
        foreach(copyto!, fields, saved)
        rethrow()
    end
end

# CIC stencil on the SBP node grid (node i at (i−1)dx), 1-based, FOLD/clamp at
# the non-periodic boundaries (no wrap). Conserves total deposited weight.
@inline function _cic_sbp(xp::T, dx::T, N::Int) where {T}
    sidx = xp / dx
    i0 = floor(Int, sidx)
    f = sidx - i0
    a = i0 + 1
    b = i0 + 2
    a = a < 1 ? 1 : (a > N ? N : a)
    b = b < 1 ? 1 : (b > N ? N : b)
    return a, b, one(T) - f, f
end

"Deposit number density n=Σw S/H and bulk velocity u=(Σw v S)/(Σw S) onto SBP nodes."
function deposit_moments!(sh::PerpShock{T}, ps::ParticleSet{1,T}) where {T}
    _validate_shock_storage(sh, ps)
    N = sh.s.n
    dx = sh.s.dx
    fill!(sh.wsum, zero(T))
    fill!(sh.mx, zero(T))
    fill!(sh.my, zero(T))
    xp = ps.x[1]
    vx = ps.v[1]
    vy = ps.v[2]
    w = ps.weight
    @inbounds for p in eachindex(w)
        a, b, wa, wb = _cic_sbp(xp[p], dx, N)
        ww = w[p]
        sh.wsum[a] += wa * ww
        sh.wsum[b] += wb * ww
        sh.mx[a] += wa * ww * vx[p]
        sh.mx[b] += wb * ww * vx[p]
        sh.my[a] += wa * ww * vy[p]
        sh.my[b] += wb * ww * vy[p]
    end
    nf = sh.nfloor
    @inbounds for i = 1:N
        vol = sh.s.H[i]
        ws = sh.wsum[i]
        sh.n[i] = ws / vol
        wsf = max(ws, nf * vol)
        sh.ux[i] = sh.mx[i] / wsf
        sh.uy[i] = sh.my[i] / wsf
    end
    return sh
end

"Electric force on the ions from the 1D perpendicular Ohm's law, without the resistive field."
function compute_E!(sh::PerpShock{T}) where {T}
    N = sh.s.n
    nf = sh.nfloor
    # :polytropic — pe is an algebraic function of n; :energy — pe is a dynamical
    # field evolved by the energy equation (do not overwrite it here).
    if sh.closure === :polytropic
        _polytropic_unfloored_pressure!(sh.pe, sh.n, sh.Te, sh.γe)
    end
    sbp_deriv!(sh.DBz, sh.Bz, sh.s)
    sbp_deriv!(sh.Dpe, sh.pe, sh.s)
    @inbounds for i = 1:N
        ninv = one(T) / max(sh.n[i], nf)
        sh.Ex[i] = -sh.uy[i] * sh.Bz[i] - sh.Bz[i] * sh.DBz[i] * ninv - sh.Dpe[i] * ninv
        sh.Ey[i] = sh.ux[i] * sh.Bz[i]
    end
    return sh
end

# narrow 2nd difference (damps the 2Δx mode that the wide D∘D would miss)
function _d2narrow!(d2::Vector{T}, f::Vector{T}, dx::T) where {T}
    n = length(f)
    fill!(d2, zero(T))
    @inbounds for i = 2:n-1
        d2[i] = (f[i+1] - 2f[i] + f[i-1]) / dx^2
    end
    return d2
end

_shock_diffusion!(sh, Bz) = _d2narrow!(sh.d2, Bz, sh.s.dx)

# A zero exterior resistive flux closes the same narrow stencil on two
# half cells. In the SBP volume norm H, B' H d2 = -sum(diff(B).^2) / dx
# and sum(H .* d2) = 0. The largest damping rate is still 4η / dx².
function _shock_zero_flux_diffusion!(sh, Bz)
    d2 = _shock_diffusion!(sh, Bz)
    d2[1] = 2 * (Bz[2] - Bz[1]) / sh.s.dx^2
    d2[end] = 2 * (Bz[end-1] - Bz[end]) / sh.s.dx^2
    return d2
end

# dBz = −∂x(ux Bz) + η ∂²Bz + SAT(inflow node N → B0)
function _bz_rhs!(
    dB::Vector{T},
    Bz::Vector{T},
    sh::PerpShock{T},
    diffusion! = _shock_diffusion!,
) where {T}
    N = sh.s.n
    @. sh.Fb = sh.ux * Bz
    sbp_deriv!(sh.DF, sh.Fb, sh.s)
    diffusion!(sh, Bz)
    @. dB = -sh.DF + sh.η * sh.d2
    dB[N] += -(sh.τ / sh.s.H[N]) * (Bz[N] - sh.B0)
    return dB
end

function _rk4_bz!(sh::PerpShock{T}, h::T, diffusion! = _shock_diffusion!) where {T}
    Bz = sh.Bz
    _bz_rhs!(sh.k1, Bz, sh, diffusion!)
    @. sh.tmp = Bz + h / 2 * sh.k1
    _bz_rhs!(sh.k2, sh.tmp, sh, diffusion!)
    @. sh.tmp = Bz + h / 2 * sh.k2
    _bz_rhs!(sh.k3, sh.tmp, sh, diffusion!)
    @. sh.tmp = Bz + h * sh.k3
    _bz_rhs!(sh.k4, sh.tmp, sh, diffusion!)
    @. Bz += h / 6 * (sh.k1 + 2sh.k2 + 2sh.k3 + sh.k4)
    return sh
end

@inline function _gather_sbp(field::Vector{T}, xp::T, dx::T, N::Int) where {T}
    a, b, wa, wb = _cic_sbp(xp, dx, N)
    return wa * field[a] + wb * field[b]
end

"Initialize carried E from the loaded particles (call once after loading)."
function init_shock!(sh::PerpShock{T}, ps::ParticleSet{1,T}) where {T}
    deposit_moments!(sh, ps)
    _polytropic_unfloored_pressure!(sh.pe, sh.n, sh.Te, sh.γe)        # consistent IC (the :energy closure evolves from here)
    compute_E!(sh)
    return sh
end

# The explicit field step damps the shortest wave at `rate` times the diffusivity. Beyond the limit
# of RK4 this wave would instead grow in every substep until the run is lost.
function _require_stable_shock_diffusion(name, diffusivity::T, substep::T, rate::T) where {T}
    iszero(diffusivity) && return nothing
    damping, limit = diffusivity * substep * rate, _integrator_real_axis_limit(:rk4)
    damping <= limit || throw(
        ArgumentError(
            "$name damps the shortest wave by $damping in a magnetic substep, but RK4 is stable " *
            "only up to $limit; increase NB or reduce dt",
        ),
    )
    return nothing
end

function _require_stable_shock_diffusion(name, sh::PerpShock{T}, substep::T) where {T}
    # Both second differences are narrow.
    diffusivity = sh.closure === :energy ? max(sh.η, sh.κe) : sh.η
    return _require_stable_shock_diffusion(name, diffusivity, substep, 4 / sh.s.dx^2)
end

"""
    step_shock!(sh, ps, dt; NB=2, injector=nothing, resistive_boundary=:zero_rate)

Advance the perpendicular shock one timestep: Boris push (E^n,B^n) → reflect at
the wall (x=0, lo-only) / absorb past the inflow (x=Lx) → deposit n,u_x →
subcycle Bz (SBP + SAT + η) → recompute E.
Injected ions fly for their sampled age without a preceding kick. An ion
that passes the wall reflects immediately. If it also passes the inflow on
its return, it leaves in this same step and its ID stays consumed.
Crossings use the opening position and drift factors. A trajectory ending
exactly on either face stays in the domain without another interaction.
The default `resistive_boundary=:zero_rate` sets the diffusive rate of
change of Bz to zero at the two endpoints. With `:zero_flux`, both
exterior faces have zero resistive electric field and the two endpoint
half cells exchange magnetic flux with their interior neighbours. Only
the resistive part of induction changes. Advection, the inflow penalty,
the force on the ions and the pressure equation keep their own rules.
Nonzero `dt` below `2*floatmin(T)` throws an `ArgumentError` before any state
changes, and so does a substep `dt/NB` in which diffusion would be unstable.
Pushes and drifts follow the normwise range contract of
[`boris_kick`](@ref): a drift whose rounded `x + dt*v` overflows although the
exact coordinate is finite is evaluated wider instead of absorbing the particle.
If the step fails, the physical fields, particles and injector counters retain
their opening values. The injector uses a trial random stream. A custom
generator must support an independent `copy` and in-place `copy!`.
"""
function step_shock!(
    sh::PerpShock{T},
    ps::ParticleSet{1,T},
    dt::Real;
    NB::Integer = 2,
    injector::Union{Nothing,ShockInjector} = nothing,
    resistive_boundary::Symbol = :zero_rate,
) where {T}
    diffusion! = if resistive_boundary === :zero_rate
        _shock_diffusion!
    elseif resistive_boundary === :zero_flux
        _shock_zero_flux_diffusion!
    else
        throw(ArgumentError("resistive_boundary must be :zero_rate or :zero_flux"))
    end
    return _step_shock!(diffusion!, sh, ps, dt; NB, injector)
end

# The case 41 diagnostic changes only the resistive second difference in the four RK stages.
# Each alternative has the same or a smaller spectral bound than the narrow stencil.
function _step_shock!(
    diffusion!::F,
    sh::PerpShock{T},
    ps::ParticleSet{1,T},
    dt::Real;
    NB::Integer,
    injector::Union{Nothing,ShockInjector},
) where {F,T}
    dtT, cycles = _magnetic_step_inputs(T, dt, NB; min_NB = 1, name = "step_shock!")
    hb = dtT / cycles
    _require_stable_shock_diffusion("step_shock!", sh, hb)
    cursor = injector === nothing ? UInt64(0) : _shock_injection_cursor(injector, ps)
    rng = injector === nothing ? nothing : _shock_trial_rng!(sh, ps, injector.rng)
    stream = injector === nothing ? nothing : injector.rng
    counters = _shock_transaction!(sh, ps, stream, rng) do trial
        _push_shock_ions!(sh, trial, dtT)
        _apply_shock_wall!(trial, sh.x[end], dtT; opening = ps.x[1])
        batch = if injector !== nothing
            _inject_face_candidate!(
                trial,
                rng,
                sh.x[end],
                -1,
                injector.n0,
                injector.drift,
                injector.vthi,
                injector.ut,
                injector.σt,
                dtT,
                injector.weight,
                injector.acc[],
                cursor,
                _shock_arrival,
            )
        end
        deposit_moments!(sh, trial)
        for _ = 1:cycles
            _rk4_bz!(sh, hb, diffusion!)
            sh.closure === :energy && _rk4_pe_energy!(sh, hb)
        end
        compute_E!(sh)
        return batch
    end
    if injector !== nothing
        _, injector.acc[], injector.nextid[] = counters
    end
    return sh
end

function _push_shock_ions!(sh::PerpShock{T}, ps, dtT) where {T}
    N, dx = sh.s.n, sh.s.dx
    xp = ps.x[1]
    vx = ps.v[1]
    vy = ps.v[2]
    vz = ps.v[3]
    # 1. push with carried E^n, B^n (native loop when the batch is certified)
    guard = !_shock_batch_certified(ps, (sh.Ex, sh.Ey), (sh.Bz,), dtT)
    @inbounds for p in eachindex(ps.weight)
        Exp = _gather_sbp(sh.Ex, xp[p], dx, N)
        Eyp = _gather_sbp(sh.Ey, xp[p], dx, N)
        Bzp = _gather_sbp(sh.Bz, xp[p], dx, N)
        fields = (Exp, Eyp, zero(T), zero(T), zero(T), Bzp, one(T), dtT)
        nx, ny, nz =
            guard ? boris_kick(vx[p], vy[p], vz[p], fields...) :
            _boris_kick_native(vx[p], vy[p], vz[p], fields...)
        vx[p] = nx
        vy[p] = ny
        vz[p] = nz
        xp[p] =
            guard ? _particle_coordinate(xp[p], nx, dtT) :
            _particle_coordinate_native(xp[p], nx, dtT)
    end
    return nothing
end

# A rounded endpoint may hide a crossing of 0, Lx or (after reflection) -Lx.
# Near these faces |v dt fraction| is at most |x| + Lx plus rounding.
# Allow for two products, one sum and subnormal intermediates. Classify
# ambiguous flights before rounding the endpoint, including a signed zero.
@inline function _shock_flight(x::T, v, dt, Lx, y, fraction = one(T)) where {T}
    if T <: _RangeGuardedFloat
        margin = max(8eps(T) * max(abs(x), Lx), 8floatmin(T))
        near = !(min(abs(y), abs(abs(y) - Lx)) > margin)
        if (near || abs(v) < floatmin(T)) && !_particle_stored_zero(v) && !iszero(dt)
            return _shock_exact_flight(x, v, dt, Lx, fraction)
        end
    end
    return (position = y, turn = y < 0, lost = abs(y) > Lx)
end

@noinline function _shock_exact_flight(x::T, v, dt, Lx, fraction) where {T}
    nearest = T <: Union{Float32,Float64} && _boris_accuracy_mode()
    y, clearance = _round_each_once(T, nearest) do Q
        position = Q(x) + Q(v) * Q(fraction) * Q(dt)
        return position, Q(Lx) - abs(position)
    end
    return (position = y, turn = signbit(y), lost = signbit(clearance))
end

@inline function _shock_arrival(Lx, v, dt, fraction, y)
    path = _shock_flight(Lx, v, dt, Lx, y, fraction)
    return abs(path.position), path.turn ? -v : v, !path.lost
end

# The row at p has completed its kick and transverse drift. Preserve the
# original order when a departure opens a slot in front of a survivor.
@inline function _shock_wall_ion!(ps::ParticleSet{D}, p, write, path) where {D}
    path.lost && return write
    write += 1
    @inbounds begin
        ps.x[1][write] = abs(path.position)
        ps.v[1][write] = path.turn ? -ps.v[1][p] : ps.v[1][p]
        if write != p
            for d = 2:D
                ps.x[d][write] = ps.x[d][p]
            end
            for c = 2:3
                ps.v[c][write] = ps.v[c][p]
            end
            ps.weight[write] = ps.weight[p]
            ps.id[write] = ps.id[p]
            ps.tag[write] = ps.tag[p]
        end
    end
    return write
end

# The 1D trial carries the drifted position alongside the untouched
# opening coordinates. In 2D and 3D finish all kicks before moving
# rows in the live particle set, then drift the normal coordinate here.
function _apply_shock_wall!(ps, Lx, dt; opening = nothing, guard = false, check_finite = false)
    xp, vx = ps.x[1], ps.v[1]
    write = 0
    @inbounds for p in eachindex(ps.weight)
        x = opening === nothing ? xp[p] : opening[p]
        y = if opening !== nothing
            xp[p]
        elseif guard
            _particle_coordinate(x, vx[p], dt)
        else
            _particle_coordinate_native(x, vx[p], dt)
        end
        check_finite && !isfinite(y) && throw(DomainError(:cn, "nonfinite trial particle advance"))
        path = _shock_flight(x, vx[p], dt, Lx, y)
        write = _shock_wall_ion!(ps, p, write, path)
    end
    if write < length(ps.weight)
        # Capture a fixed length so the moving index stays unboxed.
        count = write
        foreach(a -> resize!(a, count), _particle_arrays(ps))
    end
    return nothing
end

# ============================================================================
# §11.3 Rankine–Hugoniot two-state shock — the wall-less, shock-REST-FRAME model
# Leroy et al. 1982 uses (vs the reflecting-wall §11.2 model above): no wall;
# upstream plasma flows IN at x=Lx and downstream plasma flows OUT at x=0, with
# the shock held roughly stationary by a two-ended flux balance, and BOTH ends
# carry a mean-field B BC (B0 upstream at x=Lx, B2 downstream at x=0). The
# downstream boundary is a THERMAL reservoir (exiting ions are reinserted with a
# downstream-thermal velocity), NOT a specular wall — which is what lets the
# self-consistent ion reflection / foot develop (Leroy's α).
# ============================================================================

# Magnetic traces are either prescribed throughout RK4 or relaxed by the two SAT terms.
function _bz_rhs_leroy!(
    dB::Vector{T},
    Bz::Vector{T},
    sh::PerpShock{T},
    B_down::T,
    τ_down::T,
    fixed::Bool,
) where {T}
    N = sh.s.n
    @. sh.Fb = sh.ux * Bz
    sbp_deriv!(sh.DF, sh.Fb, sh.s)
    _d2narrow!(sh.d2, Bz, sh.s.dx)
    @. dB = -sh.DF + sh.η * sh.d2
    if fixed
        dB[1] = dB[N] = zero(T)
    else
        dB[N] += -(sh.τ / sh.s.H[N]) * (Bz[N] - sh.B0)         # upstream → B0
        dB[1] += -(τ_down / sh.s.H[1]) * (Bz[1] - B_down)      # downstream → B_down
    end
    return dB
end

function _rk4_bz_leroy!(sh::PerpShock{T}, h::T, B_down::T, τ_down::T, fixed::Bool) where {T}
    Bz = sh.Bz
    _bz_rhs_leroy!(sh.k1, Bz, sh, B_down, τ_down, fixed)
    @. sh.tmp = Bz + h / 2 * sh.k1
    _bz_rhs_leroy!(sh.k2, sh.tmp, sh, B_down, τ_down, fixed)
    @. sh.tmp = Bz + h / 2 * sh.k2
    _bz_rhs_leroy!(sh.k3, sh.tmp, sh, B_down, τ_down, fixed)
    @. sh.tmp = Bz + h * sh.k3
    _bz_rhs_leroy!(sh.k4, sh.tmp, sh, B_down, τ_down, fixed)
    @. Bz += h / 6 * (sh.k1 + 2sh.k2 + 2sh.k3 + sh.k4)
    return sh
end

# Electron energy equation, equation 6 of Leroy et al. (1982), with Jy = −∂x Bz:
#   ∂t pe = −∂x(ux pe) − (γe−1) pe ∂x ux + (γe−1) η (∂x Bz)² + κe ∂²x pe
# Ions, then moments, field, pressure and electric field advance in the order of the paper. The
# flow and the Ohmic heat in sh.Fb stay fixed within a substep.
#
# The ramp is only a few cells wide, and little heat diffuses while the plasma crosses a cell.
# Central differences then leave oscillations that reach negative pressures and can destroy the
# run. The flux between two nodes therefore takes the pressure from the upwind side, with the
# slope of van Leer (1974), which vanishes at an extremum. The pressures of both end nodes are
# prescribed.
function _pe_energy_rhs!(dpe::Vector{T}, pe::Vector{T}, sh::PerpShock{T}, γe::T) where {T}
    _pe_transport!(dpe, pe, sh.Dpe, sh.ux, sh.Fb, sh.s.dx, sh.κe, γe)
    if T <: _RangeGuardedFloat && !all(isfinite, dpe)
        _repair_pe_transport!(dpe, pe, sh, γe)
    end
    return dpe
end

function _pe_transport!(dpe, pe::Vector{T}, diffusion, ux, heat, dx, κe, γe) where {T}
    N = length(pe)
    _d2narrow!(diffusion, pe, dx)
    @. dpe = heat + κe * diffusion
    @inbounds for i = 1:N-1
        flow = (ux[i] + ux[i+1]) / 2
        donor =
            flow > 0 ? pe[i] + _van_leer_slope(pe, i, N) / 2 :
            pe[i+1] - _van_leer_slope(pe, i + 1, N) / 2
        dpe[i] -= flow * (donor + (γe - one(T)) * pe[i]) / dx
        dpe[i+1] += flow * (donor + (γe - one(T)) * pe[i+1]) / dx
    end
    dpe[1] = dpe[N] = zero(T)
    return dpe
end

# Twice the centre pressure or a single face flux can overflow even
# when the net rate is zero. Repeat the same stencil with the stored
# factors and round the net rates, including both faces, only once.
@noinline function _repair_pe_transport!(dpe::Vector{T}, pe, sh, γe) where {T}
    all(a -> all(isfinite, a), (pe, sh.ux, sh.Fb)) &&
        all(isfinite, (sh.s.dx, sh.κe, γe)) &&
        sh.s.dx > 0 || throw(DomainError(:shock, "nonfinite shock field"))
    # For a uniform pressure and velocity the flux divergence,
    # compression work and diffusion vanish exactly.
    if all(==(first(pe)), pe) && all(==(first(sh.ux)), sh.ux)
        copyto!(dpe, sh.Fb)
        dpe[1] = dpe[end] = zero(T)
        return dpe
    end
    Q = _exact_rational
    p = Q.(pe)
    rates =
        _pe_transport!(similar(p), p, similar(p), Q.(sh.ux), Q.(sh.Fb), Q(sh.s.dx), Q(sh.κe), Q(γe))
    map!(rate -> _from_exact(T, rate), dpe, rates)
    all(isfinite, dpe) || throw(DomainError(:shock, "nonfinite shock field"))
    return dpe
end

# Harmonic mean of the differences to both neighbours, or zero if they differ in sign.
@inline function _van_leer_slope(f::Vector{T}, i::Int, N::Int) where {T}
    1 < i < N || return zero(T)
    @inbounds before, after = f[i] - f[i-1], f[i+1] - f[i]
    (before > 0 && after > 0) || (before < 0 && after < 0) || return zero(T)
    return 2 * before * (after / (before + after))
end

function _rk4_pe_energy!(sh::PerpShock{T}, h::T, pe_down = nothing, fixed::Bool = false) where {T}
    N = sh.s.n
    γe = sh.γe
    sbp_deriv!(sh.DBz, sh.Bz, sh.s)                               # ∂x Bz  (= −Jy)
    @. sh.Fb = (γe - one(T)) * sh.η * sh.DBz^2                    # Ohmic source (frozen, ≥ 0)
    pe = sh.pe
    _pe_energy_rhs!(sh.k1, pe, sh, γe)
    @. sh.tmp = pe + h / 2 * sh.k1
    _pe_energy_rhs!(sh.k2, sh.tmp, sh, γe)
    @. sh.tmp = pe + h / 2 * sh.k2
    _pe_energy_rhs!(sh.k3, sh.tmp, sh, γe)
    @. sh.tmp = pe + h * sh.k3
    _pe_energy_rhs!(sh.k4, sh.tmp, sh, γe)
    @. pe += h / 6 * (sh.k1 + 2sh.k2 + 2sh.k3 + sh.k4)
    pf = sh.nfloor * sh.Te                                        # tiny positive floor
    @inbounds for i = 1:N
        pe[i] < pf && (pe[i] = pf)
    end
    # Downstream reservoir and upstream inflow.
    if fixed
        pe[1], pe[N] = pe_down, sh.Te
    else
        pe[1] = something(pe_down, _polytropic_unreferenced_pressure(T, sh.n[1], sh.Te, γe))
        pe[N] = _polytropic_unreferenced_pressure(T, sh.n[N], sh.Te, γe)
    end
    return sh
end

"""
    LeroyBoundary(rng; V1, vthi, V2, vth2, B_down, p_up, τ_down=V2, pe_down=nothing)

Two-ended flux boundary for [`step_leroy_shock!`]. Ions are conserved: each ion
leaving the domain is reinserted — with probability `p_up` as fresh upstream
inflow at x=Lx (drift −V1, thermal `vthi`), otherwise as a downstream-reservoir
ion at x=0 (into the box, thermal `vth2`). `p_up = V2/flux_per_density(V2, vth2)`
makes the net upstream inflow equal the downstream outflow n₁V₁ = n₂V₂ in steady
state. `B_down` is the downstream field BC; `τ_down` the downstream field-SAT
strength. `pe_down` is the electron pressure of the downstream reservoir with the
`:energy` closure; without it the reservoir follows the power law `Te·n^γe`.
"""
mutable struct LeroyBoundary{T,R}
    V1::T
    vthi::T
    V2::T
    vth2::T
    B_down::T
    τ_down::T
    p_up::T
    rng::R
    pe_down::Union{Nothing,T}
end
function LeroyBoundary(
    rng::R;
    V1::Real,
    vthi::Real,
    V2::Real,
    vth2::Real,
    B_down::Real,
    p_up::Real,
    τ_down::Real = V2,
    pe_down::Union{Nothing,Real} = nothing,
) where {R}
    T = float(promote_type(typeof(V1), typeof(V2), typeof(B_down)))
    params = _leroy_parameters(T, V1, vthi, V2, vth2, B_down, τ_down, p_up, pe_down)
    return LeroyBoundary{T,R}(
        params.V1,
        params.vthi,
        params.V2,
        params.vth2,
        params.B_down,
        params.τ_down,
        params.p_up,
        rng,
        params.pe_down,
    )
end

function _leroy_parameters(::Type{T}, V1, vthi, V2, vth2, B_down, τ_down, p_up, pe_down) where {T}
    (0 <= p_up <= 1) || throw(ArgumentError("p_up must be in [0,1], got $p_up"))
    pressure =
        pe_down === nothing ? nothing : _require_finite_nonnegative_real("pe_down", pe_down, T)
    return (
        V1 = _require_finite_real("V1", V1, T),
        vthi = _require_finite_nonnegative_real("vthi", vthi, T),
        V2 = _require_finite_real("V2", V2, T),
        vth2 = _require_finite_nonnegative_real("vth2", vth2, T),
        B_down = _require_finite_real("B_down", B_down, T),
        τ_down = _require_finite_real("τ_down", τ_down, T),
        p_up = T(p_up),
        pe_down = pressure,
    )
end

"""
    step_leroy_shock!(sh, ps, dt; NB=2, bc::LeroyBoundary, fixed_states=:none,
                     reinjection=:fixed_offset)

One step of the §11.3 wall-less shock-rest-frame perpendicular shock: Boris push →
two-ended particle recycle (no wall) → deposit → two-ended-BC Bz subcycle →
recompute E. Particle count is exactly conserved (recycle is in place).
Nonzero `dt` below `2*floatmin(T)` throws an `ArgumentError` before any state
changes, and so does a substep `dt/NB` in which diffusion would be unstable.
Pushes and drifts follow the normwise range contract of
[`boris_kick`](@ref): a drift whose rounded `x + dt*v` overflows although the
exact coordinate is finite is evaluated wider instead of recycling the particle.
Bath parameters are checked in the shock precision before the push. A rejected
step preserves the physical fields, particles and random stream. Custom
generators must support an independent `copy` and in-place `copy!`.

By default the field relaxes toward the two bath values and the inlet pressure
follows the deposited density. With `fixed_states=:both`, keep `Bz` at
`(bc.B_down, sh.B0)` and electron pressure at `(bc.pe_down, sh.Te)` throughout
the step, including the opening force and every RK stage. This is the constant
inlet pressure option of Leroy et al. (1982, §2) at unit upstream density.
`:magnetic` and `:pressure` prescribe only the named quantity for separate
comparisons. Fixed pressure requires `closure=:energy` and a supplied `pe_down`.
Apply the same choice on every call, including after restoring a state.

The historical `reinjection=:fixed_offset` places each returning ion a distance
`1e-6 * Lx` inside its new face. With `reinjection=:remaining_drift`, the ion
flies at its newly sampled speed for the time left in the Boris drift after
the exit. Crossing and flight time use the opening position and the
post-kick velocity, including when the endpoint rounds onto a face.
This preserves a uniform cold stream when the drift spans an integer
number of marker spacings. The opening positions must lie in the domain.
A second crossing in the same drift rejects the step so it can be retried
with a smaller `dt`. The bath selection and velocity draws are unchanged.
"""
function step_leroy_shock!(
    sh::PerpShock{T},
    ps::ParticleSet{1,T},
    dt::Real;
    NB::Integer = 2,
    bc::LeroyBoundary,
    fixed_states::Symbol = :none,
    reinjection::Symbol = :fixed_offset,
) where {T}
    dtT, cycles, params, fixed_B, fixed_pe =
        _leroy_step_inputs(sh, bc, dt, NB, fixed_states, reinjection)
    if reinjection === :remaining_drift
        Lx = sh.x[end]
        all(x -> zero(T) <= x <= Lx, ps.x[1]) ||
            throw(ArgumentError("remaining drift requires initial positions inside the domain"))
    end
    rng = _shock_trial_rng!(sh, ps, bc.rng)
    return _advance_leroy_shock!(
        sh,
        ps,
        dtT,
        cycles,
        params,
        bc.rng,
        rng,
        fixed_B,
        fixed_pe,
        reinjection,
    )
end

function _leroy_step_inputs(sh::PerpShock{T}, bc, dt, NB, fixed_states, reinjection) where {T}
    reinjection in (:fixed_offset, :remaining_drift) ||
        throw(ArgumentError("reinjection must be :fixed_offset or :remaining_drift"))
    dtT, cycles = _magnetic_step_inputs(T, dt, NB; min_NB = 1, name = "step_leroy_shock!")
    hb = dtT / cycles
    _require_stable_shock_diffusion("step_leroy_shock!", sh, hb)
    params = _leroy_parameters(
        T,
        bc.V1,
        bc.vthi,
        bc.V2,
        bc.vth2,
        bc.B_down,
        bc.τ_down,
        bc.p_up,
        bc.pe_down,
    )
    fixed_states in (:none, :magnetic, :pressure, :both) ||
        throw(ArgumentError("fixed_states must be :none, :magnetic, :pressure or :both"))
    fixed_B = fixed_states in (:magnetic, :both)
    fixed_pe = fixed_states in (:pressure, :both)
    if fixed_pe
        sh.closure === :energy && !isnothing(params.pe_down) ||
            throw(ArgumentError("fixed pressure requires the energy closure and pe_down"))
        _require_finite_nonnegative_real("Te", sh.Te, T)
    end
    fixed_B && _require_finite_real("B0", sh.B0, T)
    return dtT, cycles, params, fixed_B, fixed_pe
end

function _advance_leroy_shock!(
    sh,
    ps,
    dtT,
    cycles,
    params,
    stream,
    rng,
    fixed_B,
    fixed_pe,
    reinjection,
)
    hb = dtT / cycles
    _shock_transaction!(sh, ps, stream, rng) do trial
        # The first push must see the prescribed traces even after an ordinary
        # init_shock!, which derives the initial pressure from the marker density.
        if fixed_B || fixed_pe
            fixed_B && ((sh.Bz[1], sh.Bz[end]) = (params.B_down, sh.B0))
            fixed_pe && ((sh.pe[1], sh.pe[end]) = (params.pe_down, sh.Te))
            compute_E!(sh)
        end
        _push_shock_ions!(sh, trial, dtT)
        drift = reinjection === :remaining_drift ? dtT : nothing
        _recycle_shock_ions!(trial, sh.x[end], params, rng, drift, (x = ps.x[1], dt = dtT))
        deposit_moments!(sh, trial)
        for _ = 1:cycles
            _rk4_bz_leroy!(sh, hb, params.B_down, params.τ_down, fixed_B)
            sh.closure === :energy && _rk4_pe_energy!(sh, hb, params.pe_down, fixed_pe)
        end
        compute_E!(sh)
    end
    return sh
end

# At x=0 the travel distance before an exit is at most |v| dt, so
# roundoff in the overshoot costs O(eps dt) in the remaining time.
# Keep that path for short, normal flights. At x=Lx, subtracting Lx
# from a rounded endpoint can instead lose the entire flight.
@inline function _leroy_drift_position(x, v, incoming, Lx::T, dt, upstream, origin) where {T}
    if origin !== nothing && (
        v > 0 ||
        abs(incoming) * dt >= Lx / 2 ||
        abs(x) < floatmin(T) ||
        abs(v) < floatmin(T) ||
        abs(x / v) < floatmin(T)
    )
        return _leroy_timed_landing(origin, v, incoming, Lx, dt, upstream)
    end
    distance = x < 0 ? x : x - Lx
    isfinite(distance) && isfinite(v) && (distance < 0 ? v < 0 : v > 0) ||
        throw(DomainError(:shock, "invalid outgoing Leroy trajectory"))
    remaining = min(dt, distance / v)
    if T <: _RangeGuardedFloat && remaining < floatmin(T)
        return _leroy_short_flight(distance, v, incoming, Lx, dt, upstream)
    end
    return _leroy_landing(Lx, abs(incoming) * remaining, upstream)
end

# Reconstruct the unused time before rounding either the exit or the
# landing. A negative clearance signals a second crossing even if its
# magnitude rounds to zero. A true tie has positive zero clearance.
@noinline function _leroy_timed_landing(x, v, incoming, Lx::T, dt, upstream) where {T}
    nearest = T <: Union{Float32,Float64} && _boris_accuracy_mode()
    clearance, offset = _round_each_once(T, nearest) do Q
        face = signbit(v) ? zero(T) : Lx
        time = Q(dt) - (Q(face) - Q(x)) / Q(v)
        distance = abs(Q(incoming)) * time
        return Q(Lx) - distance, distance
    end
    signbit(clearance) &&
        throw(DomainError(:shock, "a recycled ion crosses the box again, reduce dt"))
    return upstream ? clearance : offset
end

@inline function _leroy_landing(Lx, offset, upstream)
    offset <= Lx || throw(DomainError(:shock, "a recycled ion crosses the box again, reduce dt"))
    return upstream ? Lx - offset : offset
end

# A subnormal time can still give a well-resolved displacement. Form the
# quotient and product together and round the landing coordinate once.
@noinline function _leroy_short_flight(distance, v, incoming, Lx::T, dt, upstream) where {T}
    remaining = min(_exact_rational(dt), _exact_rational(distance) / _exact_rational(v))
    offset = abs(_exact_rational(incoming)) * remaining
    return _kinematics_round(T, _leroy_landing(_exact_rational(Lx), offset, upstream))
end

function _recycle_shock_ions!(
    ps,
    Lx::T,
    bc,
    rng,
    drift::Union{Nothing,T} = nothing,
    opening = nothing,
) where {T}
    xp = ps.x[1]
    vx = ps.v[1]
    vy = ps.v[2]
    vz = ps.v[3]
    # 2. two-ended recycle (NO wall): each exiting ion is reinserted in place, as
    #    fresh upstream inflow (prob p_up) or a downstream-reservoir ion (else).
    #    Reinserted NORMAL speeds are flux-weighted (p(s) ∝ s·f_M, `flux_speed`),
    #    not volume-Maxwellian: upstream face x=Lx, inward = −x, reservoir drifts
    #    IN at V1 (a = +V1); downstream face x=0, inward = +x, reservoir drifts
    #    OUT at V2 (a = −V2). A density-weighted draw here (e.g. |vth·randn|)
    #    under-weights fast entrants and piles density up at the boundary.
    ε = Lx * T(1e-6)
    @inbounds for p in eachindex(ps.weight)
        # Historical standalone controls supply only measured overruns.
        # The public step always retains the opening coordinates.
        origin = opening === nothing ? nothing : opening.x[p]
        path =
            opening === nothing ? (position = xp[p], turn = xp[p] < 0, lost = xp[p] > Lx) :
            _shock_flight(origin, vx[p], opening.dt, Lx, xp[p])
        xp[p] = path.position
        if path.turn || path.lost
            exiting = vx[p]
            upstream = rand(rng, T) < bc.p_up
            if upstream                                 # → upstream inflow at x=Lx
                vx[p] = -flux_speed(rng, bc.V1, bc.vthi)
                vy[p] = bc.vthi * randn(rng, T)
                vz[p] = bc.vthi * randn(rng, T)
            else                                         # → downstream reservoir at x=0 (into box)
                vx[p] = flux_speed(rng, -bc.V2, bc.vth2)
                vy[p] = bc.vth2 * randn(rng, T)
                vz[p] = bc.vth2 * randn(rng, T)
            end
            all(isfinite, (vx[p], vy[p], vz[p])) ||
                throw(DomainError(:shock, "nonfinite recycled ion velocity"))
            xp[p] =
                isnothing(drift) ? (upstream ? Lx - ε : ε) :
                _leroy_drift_position(xp[p], exiting, vx[p], Lx, drift, upstream, origin)
        end
    end
    return nothing
end

"""
    shock_density_weight(n0, Lx, N)

Particle weight so a uniform load over the SBP domain `[0, Lx]` deposits density
`n0` (∫n dx = Σw exactly with the SBP norm as node volume): `w = n0·Lx/N`.
"""
function shock_density_weight(n0, Lx, N)
    isfinite(n0) && n0 >= 0 || throw(ArgumentError("n0 must be finite and non-negative"))
    isfinite(Lx) && Lx > 0 || throw(ArgumentError("Lx must be finite and positive"))
    Np = _require_positive_intlike("N", N)
    return n0 * Lx / Np
end
