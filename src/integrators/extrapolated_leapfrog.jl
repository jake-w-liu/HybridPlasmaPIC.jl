# integrator.jl — explicit hybrid leapfrog with a subcycled magnetic field.
#
# Documented time levels (the cycle below advances all of these by one dt):
#   particle position x        : integer n          (→ n+1)
#   particle velocity v        : half    n−1/2      (→ n+1/2)
#   magnetic field   B         : integer n          (→ n+1)
#   evolving electron pe        : integer n          (→ n+1, optional closure)
#   electric field   E (carried): integer n         (recomputed → n+1)
#   ion force field  E − R      : integer n         (R = ηJ − ηH∇²J, from the same Ohm's law;
#                                                   with several species see species_friction.jl)
#   moments for the B-subcycle : n+1/2 (midpoint positions x^{n+1/2}, v^{n+1/2})
#
# The loaded velocity is the physical v^0, so the FIRST step primes the leapfrog once
# (v^{-1/2} = v^0 − (dt/2)·a^0) — without it the loaded v^0 acts as v^{-1/2} and the run is only
# 1st-order in dt. This scheme is 2nd-order in dt (verified by a convergence study, incl. on
# magnetized problems); getting there needs both the priming and the step-4 u_i re-centering below.
#
# One step (CAM/CL-style; the B subcycle is RK4 for stability of the stiff
# whistler branch, with the n+1/2 ion moments held frozen across the subcycle):
#   1. Gather E^n − R^n, B^n to particles; Boris push  v^{n−1/2}→v^{n+1/2}, x^n→x^{n+1}.
#      Record midpoint positions x^{n+1/2}; wrap positions (periodic box).
#   2. Deposit frozen moments n^{n+1/2}, u_i^{n+1/2} from (x^{n+1/2}, v^{n+1/2}).
#   3. Subcycle B: integrate ∂B/∂t = −∇×E(B; frozen moments) over dt with N_B RK4
#      substeps  →  B^{n+1}.
#   4. Recompute carried E from n^{n+1}, u_i^{n+1/2}, B^{n+1}; then RE-CENTER u_i to n+1 via a
#      predictor half-kick and recompute → 2nd-order E^{n+1} (u_i^{n+1/2} alone would be 1st-order
#      in the −u_i×B convection term). See _recenter_carried_E!.
# The Boris update is centered at n; the B update is centered at n+1/2; the scheme is 2nd-order.

# Evolving pressure alone owns these grids and rollback buffers. Algebraic
# closures use `nothing`, so their hot path carries no extra array storage.
# `Eforce` is the transport-owned carried ion force and `saved_Eforce` its
# rollback copy; both are `nothing` (zero storage) for EvolvingElectrons.
mutable struct _PressureEvolutionWorkspace{D,T,F,A,G}
    ue::NTuple{3,Array{T,D}}
    divue::Array{T,D}
    kp::NTuple{4,Array{T,D}}
    ptmp::Array{T,D}
    saved::HybridFields{D,T}
    x0::NTuple{D,Vector{T}}
    v0::NTuple{3,Vector{T}}
    clock::Tuple{T,Int,T}
    Eforce::F
    saved_Eforce::F
    conduction::A
    gyrotropic::G
end

_transport_force_storage(::FourierGrid, ::ElectronClosure) = nothing
_transport_force_storage(g::FourierGrid{D,T}, ::_ScalarTransportClosure) where {D,T} =
    ntuple(_ -> zeros(T, g.n), 3)

function _pressure_workspace(g::FourierGrid{D,T}, closure, count) where {D,T}
    _evolves_pressure(closure) || return nothing
    force = _transport_force_storage(g, closure)
    conduction = _conduction_storage(g, closure)
    gyrotropic = _gyrotropic_workspace(g, closure)
    return _PressureEvolutionWorkspace{D,T,typeof(force),typeof(conduction),typeof(gyrotropic)}(
        ntuple(_ -> zeros(T, g.n), 3),
        zeros(T, g.n),
        ntuple(_ -> zeros(T, g.n), 4),
        zeros(T, g.n),
        HybridFields{D,T}(g.n; anisotropic = closure isa EvolvingCGLElectrons),
        ntuple(_ -> zeros(T, count), D),
        ntuple(_ -> zeros(T, count), 3),
        (zero(T), 0, zero(T)),
        force,
        _transport_force_storage(g, closure),
        conduction,
        gyrotropic,
    )
end


"""
    HybridStepper(g, model, shape, N::Integer)

Workspace and configuration for time-stepping ions on grid `g` under `model`
with deposition/gather `shape`. `N` is the initial total particle workspace
length, resized as needed. Pass one proton `ParticleSet` or a vector of positive
ion populations to [`init!`](@ref) and [`step!`](@ref), after setting the initial
field in `stepper.fields.B`. With [`EvolvingElectrons`](@ref),
[`TransportElectrons`](@ref), [`ConductingElectrons`](@ref),
[`FieldAlignedConductingElectrons`](@ref), [`FluxLimitedConductingElectrons`](@ref)
or [`FaceFluxLimitedConductingElectrons`](@ref), also set finite nonnegative pressure
in `stepper.fields.pe`; initialization preserves it. Algebraic closures compute
pressure from their constitutive law. Scalar transport closures additionally
allocate the carried ion force and its rollback copy (six grid arrays).
The conducting closures with Fourier derivatives add 2D grids for the heat flux and
one grid for the pressure rate before its rounding. Face flux limiting reuses exact
nodal and face work arrays and retains the work and entropy history of accepted
steps. The arrays are derived scratch.
"""
mutable struct HybridStepper{D,T,SH<:ShapeFunction,M<:_HybridModels,W}
    g::FourierGrid{D,T}
    model::M
    shape::SH
    fields::HybridFields{D,T}          # canonical B, carried E, plus Ohm scratch
    fn::Array{T,D}                     # frozen n^{n+1/2}
    fui::NTuple{3,Array{T,D}}          # frozen u_i^{n+1/2}
    Escr::NTuple{3,Array{T,D}}         # E scratch for the B-subcycle
    k1::NTuple{3,Array{T,D}}
    k2::NTuple{3,Array{T,D}}
    k3::NTuple{3,Array{T,D}}
    k4::NTuple{3,Array{T,D}}
    Btmp::NTuple{3,Array{T,D}}
    Ep::NTuple{3,Vector{T}}
    Bp::NTuple{3,Vector{T}}
    vpred::NTuple{3,Vector{T}}         # predicted v^{n+1} for the carried-E re-centering (2nd order)
    xmid::NTuple{D,Vector{T}}
    work::Vector{T}
    time::Base.RefValue{T}
    step::Base.RefValue{Int}
    last_dt::Base.RefValue{T}          # previous drift interval fixes the velocity half level
    pressure_work::W
    friction::Union{Nothing,_SpeciesFriction{D,T}} # several resistive ion species or Coulomb
end

const _HybridPopulations{D,T} = Union{ParticleSet{D,T},AbstractVector{<:ParticleSet{D,T}}}

function HybridStepper(
    g::FourierGrid{D,T},
    model::M,
    shape::SH,
    N::Integer,
) where {D,T,M<:_HybridModels,SH<:ShapeFunction}
    nc = g.n
    Np = _particle_length(N)
    _validate_evolving_model(model, T)
    pressure_work = _pressure_workspace(g, model.closure, Np)
    HybridStepper{D,T,SH,M,typeof(pressure_work)}(
        g,
        model,
        shape,
        HybridFields{D,T}(nc; anisotropic = is_anisotropic(model.closure)),
        zeros(T, nc),
        ntuple(_ -> zeros(T, nc), Val(3)),
        ntuple(_ -> zeros(T, nc), Val(3)),
        ntuple(_ -> zeros(T, nc), Val(3)),
        ntuple(_ -> zeros(T, nc), Val(3)),
        ntuple(_ -> zeros(T, nc), Val(3)),
        ntuple(_ -> zeros(T, nc), Val(3)),
        ntuple(_ -> zeros(T, nc), Val(3)),
        ntuple(_ -> zeros(T, Np), Val(3)),   # Ep
        ntuple(_ -> zeros(T, Np), Val(3)),   # Bp
        ntuple(_ -> zeros(T, Np), Val(3)),   # vpred
        ntuple(_ -> zeros(T, Np), Val(D)),   # xmid
        zeros(T, Np),
        Ref(zero(T)),
        Ref(0),
        Ref(zero(T)),                        # last_dt
        pressure_work,
        nothing,
    )
end

# The full Laplacian uses kfull, including even-axis Nyquist. Exact positive
# factors avoid a spurious infinite decay rate before the timestep comparison.
function _conduction_laplacian_gain(g)
    total = zero(Rational{BigInt})
    for axis in g.kfull
        _validate_pressure_finite(axis, "conduction Fourier metadata")
        total += maximum(k -> abs(_exact_rational(k)), axis)^2
    end
    return total
end

function _validate_conduction_substep(st::HybridStepper{D,T}, h::T) where {D,T}
    closure = st.model.closure
    if closure isa _FaceFluxTransportClosure
        _face_conduction_active(closure) || return nothing
        isfinite(h) && h > zero(T) ||
            throw(ArgumentError("face conduction requires a positive resolved subcycle"))
        _exact_rational(h) * _face_conduction_decay(closure, minimum(st.fn), st.g) < 1 || throw(
            ArgumentError("face conduction subcycle violates the strict positive transport bound"),
        )
        return nothing
    end
    # The flux-limited conductivity bound uses each actual pressure stage.
    closure isa _FluxLimitedTransportClosure && return nothing
    κ = _electron_conductivity(closure, T)
    iszero(κ) && return nothing
    return _validate_frozen_conduction_substep(
        h,
        T(closure.γ),
        _exact_rational(κ),
        minimum(st.fn),
        st.g,
    )
end

function _validate_frozen_conduction_substep(h::T, γ::T, κ, nmin, g) where {T}
    isfinite(h) && h > zero(T) ||
        throw(ArgumentError("active electron conduction requires a positive resolved substep"))
    decay_step =
        _exact_rational(h) *
        _exact_rational(_pressure_heat_gamma(γ)) *
        κ *
        _conduction_laplacian_gain(g) / _exact_rational(nmin)
    decay_step < _exact_rational(_integrator_real_axis_limit(:rk4)) || throw(
        ArgumentError("electron conduction substep violates the strict pure-diffusion RK4 bound"),
    )
    return nothing
end

_validate_conduction_stage(st, h, pressure, ::ElectronClosure) = nothing
_rk_conductivity(closure::ElectronClosure, ::Type{T}) where {T} = _electron_conductivity(closure, T)
_rk_conductivity(::_FaceFluxTransportClosure, ::Type{T}) where {T} = zero(T)

function _validate_conduction_stage(
    st::HybridStepper{D,T},
    h,
    pressure,
    c::_FluxLimitedTransportClosure,
) where {D,T}
    h isa T || throw(ArgumentError("active flux-limited conduction requires the actual RK substep"))
    κ = _flux_conductivity_upper(c, last(_temperature_extrema(pressure, st.fn)), T)
    return _validate_frozen_conduction_substep(h, T(c.γ), κ, minimum(st.fn), st.g)
end

_conduction_recommended_κ(st, κ, floor, ::ElectronClosure) = _exact_rational(κ)
function _conduction_recommended_κ(
    st::HybridStepper{D,T},
    κ,
    floor,
    c::_FluxLimitedTransportClosure,
) where {D,T}
    _validate_evolving_pressure(st.fields.pe, st.g)
    _validate_flux_pressure(st.fields.pe, c)
    θmax = _exact_rational(maximum(st.fields.pe)) / _exact_rational(floor)
    return _flux_conductivity_upper(c, θmax, T)
end

function _conduction_dt_down(::Type{T}, bound::Rational{BigInt}) where {T}
    value = _from_exact(T, bound)
    isfinite(value) || return floatmax(T)
    return _exact_rational(value) > bound ? prevfloat(value) : value
end
function _conduction_dt_down(::Type{T}, bound::AbstractFloat) where {T}
    isinf(bound) && bound > 0 && return floatmax(T)
    isfinite(bound) && bound >= 0 ||
        throw(ArgumentError("recommended timestep must be nonnegative"))
    return _conduction_dt_down(T, _exact_rational(bound))
end

"""
    recommended_dt(stepper::HybridStepper; NB=1, safety=0.8, d_i=1, Ω_ci=1)

Return a grid-precision downward-rounded recommendation using this RK4
stepper's magnetic transport coefficients. Active conducting closures also cap the
timestep using `nfloor` as a density lower bound. The spectral closures use
the frozen pure-conduction RK4 bound, and face flux limiting uses its
strict positive forward-Euler bound on each split conduction map.
Flux-limited Spitzer conductivity uses the current maximum pressure
and that density lower bound to estimate the maximum conductivity. Each actual
spectral flux-limited pressure stage is checked independently. The spectral cap
uses full Nyquist modes, and the recommendation counts magnetic/pressure
subcycles for all conduction closures. It does not bound pressure advection/compression, guarantee combined
nonlinear stability or preserve positivity. A bound below the public
`2*floatmin(T)` full-step resolution or an unresolved zero substep returns zero.
The recommendation respects the strict bound after grid-precision substep division, including at
`safety=1`. The existing grid-based overload is unchanged.

For several ion species with resistivity, the step also stays below the limit `2/ν` of their
friction, where `ν = η max(n) max(q²/m)/min(q)` contains the present charge density `n` and the
extreme values of all species. More substeps do not raise this limit.
With a [`CoulombHybridModel`](@ref) `η` is the largest value of the present state, so call this
after [`init!`](@ref) and again when the electrons cool. A viscosity `μ` counts as the
hyperresistivity `4μ/(3 min(n)²)` and adds the rate `(4/3) μ k² max(q/m)/min(n)` to `ν`.
"""
function recommended_dt(
    st::HybridStepper{D,T};
    NB::Integer = 1,
    safety::Real = 0.8,
    d_i::Real = 1.0,
    Ω_ci::Real = 1.0,
) where {D,T}
    _validate_evolving_model(st.model, T)
    # Use the same divisor as a realizable step. Keep the grid-only
    # stability calculation available for hypothetical larger counts.
    cycles = 1 <= NB <= typemax(Int) ? Int(NB) : NB
    η = _largest_resistivity(st)
    magnetic = recommended_dt(
        st.g;
        NB = cycles,
        integrator = :rk4,
        safety,
        d_i,
        Ω_ci,
        η,
        ηH = st.model.ηH + _viscous_hyperresistivity(st),
    )
    friction = _friction_rate(st.friction, st.fields.n, η) + _viscous_rate(st)
    iszero(friction) || (magnetic = min(magnetic, safety * 2 / friction))
    result = _conduction_dt_down(T, magnetic)
    (result >= 2 * floatmin(T) && !iszero(result / cycles)) || return zero(T)
    κ = _electron_conductivity(st.model.closure, T)
    iszero(κ) && return result
    floor = _require_finite_positive_real("nfloor", st.model.nfloor, T)
    closure = st.model.closure
    if closure isa _FaceFluxTransportClosure
        decay = _face_conduction_decay(closure, floor, st.g)
        limit = one(decay)
    else
        gain = _conduction_laplacian_gain(st.g)
        iszero(gain) && return result
        γ = T(closure.γ)
        κ_bound = _conduction_recommended_κ(st, κ, floor, closure)
        iszero(κ_bound) && return result
        limit = _exact_rational(_integrator_real_axis_limit(:rk4))
        decay = _exact_rational(_pressure_heat_gamma(γ)) * κ_bound * gain / _exact_rational(floor)
    end
    safety_exact = safety isa AbstractFloat ? _exact_rational(safety) : Rational{BigInt}(safety)
    bound = Rational{BigInt}(NB) * safety_exact * limit / decay
    # The largest represented admissible h avoids a potentially long search
    # in dt when h is subnormal. Match native division's promoted NB operand.
    hmax = _conduction_dt_down(T, limit / decay)
    _exact_rational(hmax) * decay < limit || (hmax = prevfloat(hmax))
    iszero(hmax) && return zero(T)
    divisor = last(promote(one(T), cycles))
    isfinite(divisor) || return zero(T)
    resolved_bound = _exact_rational(hmax) * _exact_rational(divisor)
    candidate = min(result, _conduction_dt_down(T, bound), _conduction_dt_down(T, resolved_bound))
    candidate >= 2 * floatmin(T) || return zero(T)
    h = candidate / cycles
    (!iszero(h) && _exact_rational(h) * decay < limit) || return zero(T)
    return candidate
end

_pressure_populations(ps::ParticleSet) = (ps,)
_pressure_populations(species::AbstractVector) = species

function _validate_pressure_storage(st::HybridStepper, ps)
    w = st.pressure_work
    w === nothing && return nothing
    f, g = st.fields, st.g
    _validate_hybrid_electron_storage(f, g, st.model.closure)
    w.gyrotropic === nothing || return _validate_gyrotropic_step_storage(st, ps, w.gyrotropic)
    for a in (
        st.fn,
        st.fui...,
        st.Escr...,
        st.k1...,
        st.k2...,
        st.k3...,
        st.k4...,
        st.Btmp...,
        w.ue...,
        w.divue,
        w.kp...,
        w.ptmp,
        w.saved.n,
        w.saved.ui...,
        w.saved.B...,
        w.saved.E...,
        w.saved.J...,
        w.saved.pe,
        w.saved.gradp...,
        w.saved.ninv,
        w.saved.lapJ...,
        st.Ep...,
        st.Bp...,
        st.vpred...,
        st.xmid...,
        st.work,
        w.x0...,
        w.v0...,
    )
        _particle_arrays_mightalias(f.pe, a) &&
            throw(ArgumentError("evolving pressure must have independent storage"))
    end
    for population in _pressure_populations(ps),
        a in (population.x..., population.v..., population.weight, population.id, population.tag)

        _particle_arrays_mightalias(f.pe, a) &&
            throw(ArgumentError("evolving pressure must not alias particle storage"))
    end
    _validate_transport_force_storage(st, ps, w.Eforce)
    _validate_conduction_storage(st, ps, w.conduction)
    return nothing
end

function _validate_conduction_storage(st, ps, work)
    arrays = _conduction_arrays(work)
    for (i, a) in enumerate(arrays)
        _validate_conduction_array(st, ps, a)
        for j = 1:(i-1)
            _particle_arrays_mightalias(a, arrays[j]) &&
                throw(ArgumentError("conduction scratch roles must be independent"))
        end
    end
    return nothing
end

function _validate_conduction_array(st::HybridStepper, ps, scratch_grid)
    f, w, g = st.fields, st.pressure_work, st.g
    size(scratch_grid) == g.n || throw(
        DimensionMismatch(
            "conduction scratch size $(size(scratch_grid)) does not match grid size $(g.n)",
        ),
    )
    grids = (
        f.n,
        f.ui...,
        f.B...,
        f.E...,
        f.J...,
        f.pe,
        f.gradp...,
        f.ninv,
        f.lapJ...,
        f.pforce...,
        f.cgl_dp,
        st.fn,
        st.fui...,
        st.Escr...,
        st.k1...,
        st.k2...,
        st.k3...,
        st.k4...,
        st.Btmp...,
        w.ue...,
        w.divue,
        w.kp...,
        w.ptmp,
        w.saved.n,
        w.saved.ui...,
        w.saved.B...,
        w.saved.E...,
        w.saved.J...,
        w.saved.pe,
        w.saved.gradp...,
        w.saved.ninv,
        w.saved.lapJ...,
        w.saved.pforce...,
        w.saved.cgl_dp,
        w.Eforce...,
        w.saved_Eforce...,
    )
    scratch = (
        st.Ep...,
        st.Bp...,
        st.vpred...,
        st.xmid...,
        st.work,
        w.x0...,
        w.v0...,
        g.cbuf,
        g.tbuf,
        g.abuf,
        g.sbuf,
        g.kfull...,
        g.kvec...,
        g.ik...,
        g.midx...,
    )
    for a in (grids..., scratch...)
        _particle_arrays_mightalias(scratch_grid, a) &&
            throw(ArgumentError("conduction scratch must have independent storage"))
    end
    for population in _pressure_populations(ps),
        a in (population.x..., population.v..., population.weight, population.id, population.tag)

        _particle_arrays_mightalias(scratch_grid, a) &&
            throw(ArgumentError("conduction scratch must not alias particles"))
    end
    return nothing
end

_validate_transport_force_storage(st, ps, ::Nothing) = nothing

# The carried force and its rollback copy must be independent grid arrays, as
# for stored pressure: aliasing would corrupt the paired field or rollback.
# Grid and particle-length storage are scanned as separate homogeneous tuples,
# so the per-step check stays type-stable and allocation-free in every D.
function _validate_transport_force_storage(
    st::HybridStepper{D,T},
    ps,
    force::NTuple{3,Array{T,D}},
) where {D,T}
    w, f = st.pressure_work, st.fields
    carried = (force..., w.saved_Eforce...)
    # The field type fixes Array{T,D} with one-based axes, so matching the
    # already grid-validated pressure size is the complete layout check.
    for a in carried
        size(a) == size(f.pe) || throw(
            DimensionMismatch(
                "transport force size $(size(a)) does not match grid size $(size(f.pe))",
            ),
        )
    end
    for (i, a) in enumerate(carried), j = 1:(i-1)
        _particle_arrays_mightalias(a, carried[j]) &&
            throw(ArgumentError("transport force arrays must have independent storage"))
    end
    for b in _conduction_arrays(w.conduction), a in carried
        _particle_arrays_mightalias(a, b) &&
            throw(ArgumentError("transport force must not alias conduction scratch"))
    end
    grids = (
        f.n,
        f.ui...,
        f.B...,
        f.E...,
        f.J...,
        f.pe,
        f.gradp...,
        f.ninv,
        f.lapJ...,
        f.pforce...,
        f.cgl_dp,
        st.fn,
        st.fui...,
        st.Escr...,
        st.k1...,
        st.k2...,
        st.k3...,
        st.k4...,
        st.Btmp...,
        w.ue...,
        w.divue,
        w.kp...,
        w.ptmp,
        w.saved.n,
        w.saved.ui...,
        w.saved.B...,
        w.saved.E...,
        w.saved.J...,
        w.saved.pe,
        w.saved.gradp...,
        w.saved.ninv,
        w.saved.lapJ...,
    )
    scratch = (st.Ep..., st.Bp..., st.vpred..., st.xmid..., st.work, w.x0..., w.v0...)
    for b in grids, a in carried
        _particle_arrays_mightalias(a, b) &&
            throw(ArgumentError("transport force must have independent storage"))
    end
    for b in scratch, a in carried
        _particle_arrays_mightalias(a, b) &&
            throw(ArgumentError("transport force must have independent storage"))
    end
    for population in _pressure_populations(ps), a in carried
        aliased =
            any(b -> _particle_arrays_mightalias(a, b), population.x) ||
            any(b -> _particle_arrays_mightalias(a, b), population.v) ||
            _particle_arrays_mightalias(a, population.weight) ||
            _particle_arrays_mightalias(a, population.id) ||
            _particle_arrays_mightalias(a, population.tag)
        aliased && throw(ArgumentError("transport force must not alias particle storage"))
    end
    return nothing
end

function _validate_pressure_step_state(st::HybridStepper{D,T}, ps) where {D,T}
    _validate_evolving_model(st.model, T)
    st.pressure_work === nothing && return nothing
    _validate_pressure_storage(st, ps)
    # The transaction copies x/v before deposition; validate their canonical
    # layout here so MPI ranks reject malformed storage collectively.
    for population in _pressure_populations(ps)
        _validate_moment_particles(population)
    end
    _validate_evolving_pressure(st.fields.pe, st.g)
    _validate_flux_pressure(st.fields.pe, st.model.closure)
    _validate_gyrotropic_step_inputs(st, ps, st.pressure_work.gyrotropic)
    for a in (st.fields.B..., st.fields.E...)
        _validate_pressure_finite(a, "evolving-pressure field input")
    end
    _validate_field_aligned_direction(st.model.closure, st.fields.B, T)
    _validate_transport_step_inputs(st, ps, st.pressure_work.Eforce)
    return nothing
end

_validate_transport_step_inputs(st, ps, ::Nothing) = nothing

function _validate_transport_step_inputs(st, ps, force::NTuple{3})
    # The scalar interface deposits proton-normalized number density; only a
    # unit charge makes it the charge density the paired energy balance needs.
    ps isa ParticleSet &&
        !isone(ps.q) &&
        throw(
            ArgumentError(
                "transport scalar populations require q = 1; use a one-element collection",
            ),
        )
    for a in force
        _validate_pressure_finite(a, "transport carried ion force")
    end
    return nothing
end

_copy_transport_force!(::Nothing, ::Nothing) = nothing
function _copy_transport_force!(destination::NTuple{3}, source::NTuple{3})
    foreach(copyto!, destination, source)
    return nothing
end

function _save_pressure_transaction!(st::HybridStepper{D,T}, ps) where {D,T}
    w = st.pressure_work
    w === nothing && return nothing
    total_count = sum(nparticles(p) for p in _pressure_populations(ps); init = 0)
    if length(w.v0[1]) != total_count
        w.x0 = ntuple(_ -> Vector{T}(undef, total_count), D)
        w.v0 = ntuple(_ -> Vector{T}(undef, total_count), 3)
    end
    _copy_hybrid_fields!(w.saved, st.fields)
    _copy_transport_force!(w.saved_Eforce, w.Eforce)
    _save_friction!(st.friction)
    _save_face_conduction_history!(w.conduction)
    offset = 0
    for population in _pressure_populations(ps)
        population_count = nparticles(population)
        for d = 1:D
            copyto!(w.x0[d], offset + 1, population.x[d], 1, population_count)
        end
        for c = 1:3
            copyto!(w.v0[c], offset + 1, population.v[c], 1, population_count)
        end
        offset += population_count
    end
    w.clock = (st.time[], st.step[], st.last_dt[])
    return nothing
end

function _restore_pressure_transaction!(
    st::HybridStepper{D,T},
    ps,
    friction = st.friction,
) where {D,T}
    w = st.pressure_work
    w === nothing && return nothing
    _copy_hybrid_fields!(st.fields, w.saved)
    _copy_transport_force!(w.Eforce, w.saved_Eforce)
    st.friction = friction
    _restore_friction!(friction)
    _restore_face_conduction_history!(w.conduction)
    offset = 0
    for population in _pressure_populations(ps)
        count = nparticles(population)
        for d = 1:D
            copyto!(population.x[d], 1, w.x0[d], offset + 1, count)
        end
        for c = 1:3
            copyto!(population.v[c], 1, w.v0[c], offset + 1, count)
        end
        offset += count
    end
    st.time[], st.step[], st.last_dt[] = w.clock
    return nothing
end

function _validate_pressure_electric!(st::HybridStepper)
    st.pressure_work === nothing && return nothing
    for a in st.fields.E
        _validate_pressure_finite(a, "evolving-pressure carried electric field")
    end
    _validate_transport_force_finite(st.pressure_work.Eforce)
    return nothing
end

_validate_transport_force_finite(::Nothing) = nothing
function _validate_transport_force_finite(force::NTuple{3})
    for a in force
        _validate_pressure_finite(a, "transport carried ion force")
    end
    return nothing
end

function _resize_hybrid_particle_workspaces!(st, n::Integer)
    n >= 0 || throw(ArgumentError("particle workspace length must be nonnegative, got $n"))
    N = Int(n)
    D = length(st.xmid)
    T = eltype(st.work)
    length(st.work) == N &&
        all(length(st.Ep[c]) == N for c = 1:3) &&
        all(length(st.Bp[c]) == N for c = 1:3) &&
        all(length(st.vpred[c]) == N for c = 1:3) &&
        all(length(st.xmid[d]) == N for d = 1:D) &&
        return st

    st.Ep = ntuple(_ -> Vector{T}(undef, N), 3)
    st.Bp = ntuple(_ -> Vector{T}(undef, N), 3)
    st.vpred = ntuple(_ -> Vector{T}(undef, N), 3)
    st.xmid = ntuple(_ -> Vector{T}(undef, N), D)
    st.work = Vector{T}(undef, N)
    return st
end

function _validate_hybrid_species(ps::ParticleSet)
    _validated_boris_factor(ps)
    return nparticles(ps)
end

function _require_independent_hybrid_species(species)
    for (i, ps) in enumerate(species)
        _particle_components_mightalias(ps) &&
            throw(ArgumentError("hybrid particle components must not alias"))
        for (j, other) in enumerate(species)
            j >= i && break
            _particle_sets_mightalias(ps, other) &&
                throw(ArgumentError("hybrid populations must have independent particle storage"))
        end
    end
    return nothing
end

function _validate_hybrid_species(species::AbstractVector{<:ParticleSet{D,T}}) where {D,T}
    _require_independent_hybrid_species(species)
    total = 0
    for ps in species
        _validated_boris_factor(ps)
        _stored_positive(ps.q) || throw(ArgumentError("hybrid ion charge must be positive"))
        n = nparticles(ps)
        for a in (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)
            length(a) == n || throw(DimensionMismatch("hybrid particle arrays must have length $n"))
            _check_particle_vector_axes(:hybrid_particle, a, n)
        end
        _validate_particle_positions(ps)
        _require_finite_particle_velocities(ps, "hybrid stepping")
        for w in ps.weight
            isfinite(w) && _stored_nonnegative(w) ||
                throw(ArgumentError("hybrid particle weights must be finite and nonnegative"))
        end
        n <= typemax(Int) - total || throw(ArgumentError("total particle count exceeds Int"))
        total += n
    end
    return total
end

# Each population gets a contiguous part of the existing total-length buffers.
function _hybrid_particle_workspace(st, indices)
    return (
        Ep = map(a -> view(a, indices), st.Ep),
        Bp = map(a -> view(a, indices), st.Bp),
        vpred = map(a -> view(a, indices), st.vpred),
        xmid = map(a -> view(a, indices), st.xmid),
        work = view(st.work, indices),
    )
end

# Serial and MPI callers share raw moments; MPI reduces across ranks before
# either caller converts the momentum density to bulk velocity.
function _hybrid_integer_raw_moments!(st, ps::ParticleSet{D,T}) where {D,T}
    _deposit_density_momentum_moments!(st.fields.n, st.fields.ui, ps, st.g, st.shape, st.work)
    _keep_species_moments!(st.friction, 1, st.fields.n, st.fields.ui, ps.q)
    return st
end

function _hybrid_integer_raw_moments!(st, species::AbstractVector{<:ParticleSet{D,T}}) where {D,T}
    f = st.fields
    _zero_ion_moments!(f.n, f.ui)
    offset = 0
    for (s, ps) in enumerate(species)
        n = nparticles(ps)
        work = view(st.work, (offset+1):(offset+n))
        _accumulate_charge_moments!(f.n, f.ui, ps, st.g, st.shape, st.fn, st.fui, work)
        _keep_species_moments!(st.friction, s, st.fn, st.fui, ps.q)
        offset += n
    end
    return st
end

function _hybrid_integer_moments!(st, ps)
    _hybrid_integer_raw_moments!(st, ps)
    _normalize_ion_moments!(st.fields.n, st.fields.ui, eltype(st.fields.n)(st.model.nfloor))
    _mix_friction!(st.friction, _mixed_resistivity(st.model))
    return st
end

"""
    init!(stepper, ps)
    init!(stepper, species::AbstractVector)

Compute the carried electric field E⁰ from the initial particle moments and
`stepper.fields.B`. Call once after loading particles and setting B. With
[`EvolvingElectrons`](@ref), set finite nonnegative `stepper.fields.pe` first;
initialization preserves it, including an exact zero cold state. Reinitialization
also preserves pressure and resets the clock and leapfrog phase. A rejected
evolving-pressure initialization restores public fields and clocks.
Collection calls combine positive ion populations with their own charge and mass
using charge-weighted moments. Populations require independent storage and a
common time level. Reinitialize when adding populations loaded at a new physical
velocity time level. Empty populations contribute zero moments.
[`TransportElectrons`](@ref), [`ConductingElectrons`](@ref),
[`FieldAlignedConductingElectrons`](@ref) and [`FluxLimitedConductingElectrons`](@ref) also compute the carried ion force and require
the initial density to be finite and at least `nfloor` in every cell.
Unequal field-aligned conductivities require a nonzero seeded B direction.
Active spectral flux limiting requires positive pressure or a wholly cold state.
[`FaceFluxLimitedConductingElectrons`](@ref) admits mixed cold and positive pressure.
"""
function init!(st::HybridStepper{D,T}, ps::_HybridPopulations{D,T}) where {D,T}
    count = ps isa ParticleSet ? nparticles(ps) : _validate_hybrid_species(ps)
    _validate_pressure_step_state(st, ps)
    friction = st.friction
    _save_pressure_transaction!(st, ps)
    completed = false
    try
        _prepare_friction!(st, ps; replace = true)
        _resize_hybrid_particle_workspaces!(st, count)
        _hybrid_integer_moments!(st, ps)
        _carried_ohms_law!(st)
        _validate_pressure_electric!(st)
        history = _prepare_hybrid_initial_history(st, st.model.closure)
        _publish_hybrid_thermal_history!(st, history)
        st.time[] = zero(T)                 # (re)start at t=0; step==0 triggers leapfrog priming
        st.step[] = 0
        st.last_dt[] = zero(T)
        completed = true
        return st
    finally
        # Cleanup only: the original exception/stack propagates, including interrupts.
        completed || _restore_pressure_transaction!(st, ps, friction)
    end
end

# F = −∇×E(Btrial; frozen moments) into out
@inline function _bfield_rhs!(
    out::NTuple{3,<:Array{T,D}},
    Btrial::NTuple{3,<:Array{T,D}},
    st::HybridStepper{D,T},
) where {D,T}
    f = st.fields
    source_risk = false
    # frozen pe/∇pe/ninv (scalar) or the frozen ∇·P_e force (anisotropic/CGL) were
    # precomputed once per step; only the B-dependent part is evaluated here each subcycle
    # stage. The `is_anisotropic` test is compile-time-resolved from the closure type, so
    # scalar closures keep the exact original call below.
    if is_anisotropic(st.model.closure)
        # the gyrotropic force depends on the field DIRECTION b, so it must track the trial
        # B within the subcycle (a step-frozen b would misalign as B_⊥ grows and drive a
        # numerical instability); recompute ∇·P_e(n^{n+1/2}, B_trial) each stage.
        _anisotropic_pressure_force!(f, st.fn, Btrial, st.model.closure, st.g)
        _ohm_Efield_aniso!(
            st.Escr,
            st.fui,
            Btrial,
            f.J,
            f.lapJ,
            f.pforce,
            f.ninv,
            T(st.model.η),
            T(st.model.ηH),
            st.g,
        )
    else
        source_risk = _ohm_Efield!(
            st.Escr,
            st.fui,
            Btrial,
            f.J,
            f.lapJ,
            f.gradp,
            f.ninv,
            T(st.model.η),
            T(st.model.ηH),
            st.g,
        )
    end
    _add_friction_field!(st.Escr, f.J, st.friction)
    _add_viscosity!(st.Escr, st.friction, st.model, st.fui, f.J, f.ninv, st.g)
    _apply_electron_inertia!(st.Escr, T(st.model.de2), st.g)   # E ← E/(1+d_e²k²) if de2>0
    # This bounded route repairs finite product-range events, not general
    # normal source rounding or FFT conditioning. CGL/inertia/hyper stay separate.
    # The friction of several species is not among its sources either.
    if source_risk &&
       st.friction === nothing &&
       iszero(st.model.de2) &&
       iszero(st.model.ηH) &&
       _boris_accuracy_mode()
        source = _ohm_original_source(st.fui, Btrial, f.J, f.gradp, f.ninv, T(st.model.η), st.g)
        _ohm_original_faraday_rhs!(out, source, st.Escr, st.g)
    else
        faraday_rhs!(out, st.Escr, st.g)
    end
    return out
end

# Scalar RK affine arithmetic retains the original duration through range repair.
# The divisor and weights are the fixed RK4 tableau, not rounded rate storage.
struct _RK4Affine{T}
    h::T
    coefficient::T
    divisor::Int
    native_context::Bool
end

function _RK4Affine(h::T, divisor::Int) where {T}
    coefficient = divisor == 1 ? h : h / divisor
    native_context = !(T <: _RangeGuardedFloat) || _boris_accuracy_mode()
    return _RK4Affine{T}(h, coefficient, divisor, native_context)
end

# Adding zero is exact in the admitted native context. Cancellation of two
# nonzero rounded terms can conceal a smaller earlier contribution.
@inline _rk4_sum_in_range(value::T, a::T, b::T) where {T} =
    isfinite(value) & ((abs(value) >= floatmin(T)) | iszero(a) | iszero(b))

@inline _rk4_coefficient_in_range(op::_RK4Affine{T}) where {T} =
    isfinite(op.coefficient) & ((abs(op.coefficient) >= floatmin(T)) | iszero(op.h))

# Whether `value + rest` equals the RK combination exactly: the error-free expansion of
# `divisor * (value + rest - start) - h * Σ weights * rates` then has only zero terms.
@noinline function _rk4_pair_is_exact(pair, start, h, divisor, rates, weights)
    weighted = map((weight, rate) -> Float64(weight) * Float64(rate), weights, rates)
    all(map((w, r, x) -> iszero(fma(Float64(w), Float64(r), -x)), weights, rates, weighted)) ||
        return false
    products = (
        map(x -> _eft_two_product(x, divisor), pair)...,
        _eft_two_product(-start, divisor),
        map(x -> _eft_two_product(-h, x), weighted)...,
    )
    # A product needs an exact remainder: it is zero or far above the subnormal range.
    factors = (pair..., start, map(x -> iszero(h) ? h : x, weighted)...)
    all(map((p, x) -> iszero(x) || 0x1p-900 <= abs(p[1]) <= 0x1p900, products, factors)) ||
        return false
    return all(iszero, _eft_expansion(reduce((a, b) -> (a..., b...), products)))
end

# The rounding of an exact `value + rest` from an error-free sum. At Float64 the sum has
# already rounded it, ties included. At Float32 a nonzero rest can decide a second tie.
@inline _exact_pair_rounding(::Type{Float64}, value, rest) = iszero(value) ? 0.0 : value, true
@inline function _exact_pair_rounding(::Type{Float32}, value, rest)
    rounded = Float32(value)
    return iszero(value) ? 0.0f0 : rounded, iszero(rest) && isfinite(rounded)
end

# The complete combination from double-double sums, with whether it is certainly
# rounded once from the exact value. With N rates, all neglected roundings stay
# below (N + 8)² * 2^-106 times the magnitude of the terms. `bound` is four times that.
@inline function _rk4_affine_certified(
    op::_RK4Affine{T},
    initial::T,
    rates::NTuple{N,T},
    weights::NTuple{N,Int},
) where {N,T<:Union{Float32,Float64}}
    op.native_context || return zero(T), false
    h, divisor, start = Float64(op.h), Float64(op.divisor), Float64(initial)
    head = tail = size = 0.0
    for (rate, weight) in zip(rates, weights)
        term, rest = _eft_two_product(Float64(weight), Float64(rate))
        head, low = _eft_two_sum(head, term)
        tail += low + rest
        size += abs(term)
    end
    magnitude = abs(start) + abs(h) * size / divisor
    iszero(start) && iszero(size) && return zero(T), isfinite(h)
    0x1p-400 <= magnitude <= 0x1p500 && size <= 0x1p500 && abs(h) <= 0x1p500 ||
        return zero(T), false
    product, rest = _eft_two_product(head, h)
    rest = fma(tail, h, rest)
    quotient = product / divisor
    # One fused step returns the exact remainder of the division.
    remainder = fma(-quotient, divisor, product)
    total, low = _eft_two_sum(start, quotient)
    value, rest = _eft_two_sum(total, low + (remainder + rest) / divisor)
    bound = 4 * Float64(N + 8)^2 * 0x1p-106 * magnitude
    rounded, resolved = _certain_rounding(T, value, value + (rest - bound), value + (rest + bound))
    resolved && return rounded, true
    # A binary duration often gives a tie or a zero, which no bound can decide.
    _rk4_pair_is_exact((value, rest), start, h, divisor, rates, weights) || return zero(T), false
    return _exact_pair_rounding(T, value, rest)
end
_rk4_affine_certified(op::_RK4Affine{T}, initial, rates, weights) where {T} = zero(T), false

@noinline function _rk4_affine_exact(op::_RK4Affine{T}, initial, rates, weights) where {T}
    certified, resolved = _rk4_affine_certified(op, initial, rates, weights)
    resolved && return certified
    Q = _exact_rational
    total = zero(Rational{BigInt})
    for (rate, weight) in zip(rates, weights)
        total += weight * Q(rate)
    end
    return _from_exact(T, Q(initial) + Q(op.h) * total / op.divisor)
end

@inline function _rk4_affine_native(
    op::_RK4Affine{T},
    initial::T,
    rate::T,
    ops::_ScalarOps = _DefaultScalarOps(),
) where {T}
    increment = _scalar_mul(ops, op.coefficient, rate)
    value = _scalar_add(ops, initial, increment)
    T <: _RangeGuardedFloat || return (value = value, resolved = true)
    all(isfinite, (initial, op.h, rate)) || return (value = value, resolved = true)
    resolved =
        op.native_context &
        _rk4_coefficient_in_range(op) &
        _kinematics_product_in_range(increment, op.coefficient, rate) &
        _rk4_sum_in_range(value, initial, increment)
    return (value = value, resolved = resolved)
end

@inline function _rk4_affine_native(
    op::_RK4Affine{T},
    initial::T,
    k1::T,
    k2::T,
    k3::T,
    k4::T,
    ops::_ScalarOps = _DefaultScalarOps(),
) where {T}
    twice2, twice3 = _scalar_mul(ops, 2, k2), _scalar_mul(ops, 2, k3)
    sum12 = _scalar_add(ops, k1, twice2)
    sum123 = _scalar_add(ops, sum12, twice3)
    rate = _scalar_add(ops, sum123, k4)
    increment = _scalar_mul(ops, op.coefficient, rate)
    value = _scalar_add(ops, initial, increment)
    T <: _RangeGuardedFloat || return (value = value, resolved = true)
    all(isfinite, (initial, op.h, k1, k2, k3, k4)) || return (value = value, resolved = true)
    resolved =
        op.native_context &
        _rk4_coefficient_in_range(op) &
        _kinematics_product_in_range(twice2, T(2), k2) &
        _kinematics_product_in_range(twice3, T(2), k3) &
        _rk4_sum_in_range(sum12, k1, twice2) &
        _rk4_sum_in_range(sum123, sum12, twice3) &
        _rk4_sum_in_range(rate, sum123, k4) &
        _kinematics_product_in_range(increment, op.coefficient, rate) &
        _rk4_sum_in_range(value, initial, increment)
    return (value = value, resolved = resolved)
end

@inline function (op::_RK4Affine{T})(initial::T, rate::T) where {T}
    native = _rk4_affine_native(op, initial, rate)
    return native.resolved ? native.value : _rk4_affine_exact(op, initial, (rate,), (1,))
end

@inline function (op::_RK4Affine{T})(initial::T, k1::T, k2::T, k3::T, k4::T) where {T}
    native = _rk4_affine_native(op, initial, k1, k2, k3, k4)
    return native.resolved ? native.value :
           _rk4_affine_exact(op, initial, (k1, k2, k3, k4), (1, 2, 2, 1))
end

# One stored array of an RK stage. `sources` holds the same array of every rate.
function _rk4_affine_array!(out, base, sources, affine, admitted, message)
    for i in eachindex(out, base)
        value = affine(base[i], map(a -> a[i], sources)...)
        admitted(value) || throw(ArgumentError(message))
        out[i] = value
    end
    return nothing
end

# one RK4 substep of size h on canonical B (st.fields.B), frozen moments
function _rk4_B!(st::HybridStepper{D,T}, h::T) where {D,T}
    B = st.fields.B
    half, full, final = _RK4Affine(h, 2), _RK4Affine(h, 1), _RK4Affine(h, 6)
    _bfield_rhs!(st.k1, B, st)
    for c = 1:3
        @. st.Btmp[c] = half(B[c], st.k1[c])
    end
    _bfield_rhs!(st.k2, st.Btmp, st)
    for c = 1:3
        @. st.Btmp[c] = half(B[c], st.k2[c])
    end
    _bfield_rhs!(st.k3, st.Btmp, st)
    for c = 1:3
        @. st.Btmp[c] = full(B[c], st.k3[c])
    end
    _bfield_rhs!(st.k4, st.Btmp, st)
    for c = 1:3
        @. B[c] = final(B[c], st.k1[c], st.k2[c], st.k3[c], st.k4[c])
    end
    return B
end

# Constant transport adds ηJ to the field that drives Faraday and the matching
# positive Ohmic heat, both from this stage's current. The ideal closure and η=0
# leave the stage arithmetic untouched. A stage with hyperresistivity never gets
# here, because `_transport_hyperpressure_rhs!` completes it.
_add_transport_stage_sources!(st, rate) = _add_transport_stage_sources!(st, rate, st.model.closure)
_add_transport_stage_sources!(st, rate, ::ElectronClosure) = nothing
function _add_transport_stage_sources!(
    st::HybridStepper,
    rate::Array{T},
    closure::_ScalarTransportClosure,
) where {T}
    f, η = st.fields, T(st.model.η)
    if !iszero(η)
        _add_ohmic_field!(st.Escr, st.Escr, f.J, η)
        _add_ohmic_pressure_heating!(rate, f.J, T(closure.γ), η)
    end
    return nothing
end

# One coupled field RHS: E/J and pressure transport use the same B/p stage.
function _bpressure_rhs!(
    outB,
    outp,
    Btrial,
    ptrial,
    st::HybridStepper{D,T},
    cycle,
    stage,
    h = nothing,
) where {D,T}
    f, w, g = st.fields, st.pressure_work, st.g
    _validate_evolving_pressure(ptrial, g; subcycle = cycle, stage)
    for a in Btrial
        _validate_pressure_finite(a, "evolving-pressure magnetic stage")
    end
    _validate_field_aligned_direction(st.model.closure, Btrial, T)
    gradient!(f.gradp, ptrial, g)
    source_risk =
        _ohm_Efield!(st.Escr, st.fui, Btrial, f.J, f.lapJ, f.gradp, f.ninv, zero(T), zero(T), g)
    # Capture original gradp before any pressure/heating owner reuses scratch.
    # The physical ideal force must fit independently of its Ohmic completion.
    source = nothing
    if st.friction === nothing &&
       iszero(st.model.de2) &&
       iszero(st.model.ηH) &&
       _boris_accuracy_mode() &&
       (source_risk || _ohm_ohmic_source_risk(f.J, T(st.model.η)))
        for component in st.Escr
            _validate_pressure_finite(component, "original-product ideal electric field")
        end
        source = _ohm_original_source(st.fui, Btrial, f.J, f.gradp, f.ninv, T(st.model.η), g)
    end
    _find_resistivity!(st, st.fn, ptrial)
    _add_friction_field!(st.Escr, f.J, st.friction)
    _add_viscosity!(st.Escr, st.friction, st.model, st.fui, f.J, f.ninv, st.g)
    electron_velocity!(w.ue, st.fui, f.J, st.fn; nfloor = T(st.model.nfloor))
    heat = if iszero(_rk_conductivity(st.model.closure, T))
        nothing
    else
        _validate_conduction_stage(st, h, ptrial, st.model.closure)
        _conduction_heat!(w.conduction, st.model.closure, ptrial, st.fn, Btrial, g)
    end
    if _transports_electrons(st.model.closure) && !iszero(T(st.model.ηH))
        return _transport_hyperpressure_rhs!(outB, outp, Btrial, ptrial, st, g, heat)
    end
    γ, η = T(st.model.closure.γ), T(st.model.η)
    if heat !== nothing
        iszero(η) || _add_ohmic_field!(st.Escr, st.Escr, f.J, η)
        _complete_transport_pressure_rhs!(
            outp,
            ptrial,
            w.ue,
            f.J,
            γ,
            η,
            zero(T),
            g;
            heat,
            rate = w.conduction.rate,
        )
    else
        active, derivative_risk =
            _prepare_scalar_pressure_rhs!(outp, ptrial, w.ue, f.gradp, w.divue, f.J, γ, η, g)
        _add_transport_stage_sources!(st, outp)
        _complete_scalar_pressure_if_needed!(
            outp,
            ptrial,
            w.ue,
            f.gradp,
            w.divue,
            f.J,
            γ,
            η,
            active,
            g;
            derivative_risk,
        )
    end
    if source === nothing
        faraday_rhs!(outB, st.Escr, g)
    else
        _ohm_original_faraday_rhs!(outB, source, st.Escr, g)
    end
    _add_friction_heating!(outp, f.J, γ, st.friction)
    _validate_pressure_finite(outp, "evolving-pressure rate")
    for a in outB
        _validate_pressure_finite(a, "evolving-pressure magnetic rate")
    end
    return nothing
end

function _transport_stage_range_risk(st, ptrial, g::FourierGrid{D,T}, gains) where {D,T}
    f, w = st.fields, st.pressure_work
    for c = 1:3
        stats = _transport_input_stats(f.J[c])
        for d = 1:D
            _transport_channel_range_risk(stats, gains[d], g) && return true
            if iseven(g.n[d])
                nyquist_gain = Float64(abs(g.kfull[d][g.n[d]÷2+1]))
                _transport_channel_range_risk(stats, nyquist_gain, g) && return true
            end
        end
    end
    return _transport_pressure_derivative_range_risk(ptrial, w.ue, f.gradp, g, gains)
end

function _transport_rate_range_risk(
    outB,
    outp,
    receipt,
    gains,
    pressure_active,
    magnetic_active,
    ::Type{T},
) where {T}
    pnorm, bnorm = zero(T), zero(T)
    for value in outp
        isfinite(value) || return true
        pnorm = max(pnorm, abs(value))
    end
    for component in outB, value in component
        isfinite(value) || return true
        bnorm = max(bnorm, abs(value))
    end
    pressure_active && pnorm < 32floatmin(T) && return true
    magnetic_active || return false
    gain = 0.0
    for value in gains
        gain = _transport_upadd(gain, value)
    end
    iszero(gain) && return false
    # Inclusive, dimensionless engineering routing threshold. It is never a
    # rejection certificate or permission for large local arithmetic error.
    bound = _transport_upmul(gain, receipt.source_scale) / 1024
    return Float64(bnorm) <= bound
end

# Concrete grid specialization keeps ordinary tuple loops and range bookkeeping
# allocation-free. Only the exact cold equation owners allocate field storage.
function _transport_hyperpressure_rhs!(
    outB,
    outp::Array{T,D},
    Btrial,
    ptrial,
    st,
    g::FourierGrid{D,T},
    heat,
) where {D,T}
    f, w, model = st.fields, st.pressure_work, st.model
    η, ηH, γ = T(model.η), T(model.ηH), T(model.closure.γ)
    current_active = any(_transport_input_stats(a).varies for a in f.J)
    gains = _transport_derivative_gains(g)
    cold = _transport_stage_range_risk(st, ptrial, g, gains)
    pressure_active, magnetic_active = current_active, false
    if !cold
        magnetic_active = _transport_faraday_sources_active(st.Escr, f.J, η, ηH, g)
        if heat === nothing
            divergence!(w.divue, w.ue, g)
            pressure_active = _transport_pressure_rhs_with_activity!(
                outp,
                ptrial,
                w.ue,
                f.gradp,
                w.divue,
                γ,
                f.J,
                η,
                current_active,
                Val(D),
            )
        end
    end
    receipt = _add_complete_transport_field!(st.Escr, st.Escr, f.J, f.lapJ, η, ηH, g)
    cold |= receipt.cold
    if !cold
        if heat === nothing
            iszero(η) || _add_ohmic_pressure_heating!(outp, f.J, γ, η)
            cold = !_add_represented_hyperresistive_heating!(outp, f.J, f.gradp, w.divue, γ, ηH, g)
        else
            # The complete rate contains every source and needs no check of its range.
            pressure_active = false
            _complete_transport_pressure_rhs!(
                outp,
                ptrial,
                w.ue,
                f.J,
                γ,
                η,
                ηH,
                g;
                heat,
                rate = w.conduction.rate,
            )
        end
        if !cold
            faraday_rhs!(outB, st.Escr, g)
            cold = _transport_rate_range_risk(
                outB,
                outp,
                receipt,
                gains,
                pressure_active,
                magnetic_active,
                T,
            )
        end
    end
    if cold
        _complete_transport_stage_rhs!(outB, outp, Btrial, ptrial, st, g, heat)
    end
    _add_friction_heating!(outp, f.J, γ, st.friction)
    _validate_pressure_finite(outp, "evolving-pressure rate")
    for component in outB
        _validate_pressure_finite(component, "evolving-pressure magnetic rate")
    end
    return nothing
end

@noinline function _complete_transport_stage_rhs!(
    outB,
    outp::Array{T,D},
    Btrial,
    ptrial,
    st,
    g::FourierGrid{D,T},
    heat,
) where {D,T}
    f, w, model = st.fields, st.pressure_work, st.model
    ideal = ntuple(_ -> similar(ptrial), 3)
    gradient!(f.gradp, ptrial, g)
    _ohm_Efield!(ideal, st.fui, Btrial, f.J, f.lapJ, f.gradp, f.ninv, zero(T), zero(T), g)
    _add_friction_field!(ideal, f.J, st.friction)
    _add_viscosity!(ideal, st.friction, st.model, st.fui, f.J, f.ninv, g)
    for component in ideal
        _validate_pressure_finite(component, "transport ideal electric field")
    end
    _complete_transport_pressure_rhs!(
        outp,
        ptrial,
        w.ue,
        f.J,
        T(model.closure.γ),
        T(model.η),
        T(model.ηH),
        g;
        heat,
    )
    _complete_transport_faraday_rhs!(outB, ideal, f.J, T(model.η), T(model.ηH), g)
    return nothing
end

function _rk4_Bp!(st::HybridStepper{D,T}, h::T, cycle) where {D,T}
    B, pe, w = st.fields.B, st.fields.pe, st.pressure_work
    half, full, final = _RK4Affine(h, 2), _RK4Affine(h, 1), _RK4Affine(h, 6)
    _bpressure_rhs!(st.k1, w.kp[1], B, pe, st, cycle, 1, h)
    for c = 1:3
        @. st.Btmp[c] = half(B[c], st.k1[c])
    end
    @. w.ptmp = half(pe, w.kp[1])
    _bpressure_rhs!(st.k2, w.kp[2], st.Btmp, w.ptmp, st, cycle, 2, h)
    for c = 1:3
        @. st.Btmp[c] = half(B[c], st.k2[c])
    end
    @. w.ptmp = half(pe, w.kp[2])
    _bpressure_rhs!(st.k3, w.kp[3], st.Btmp, w.ptmp, st, cycle, 3, h)
    for c = 1:3
        @. st.Btmp[c] = full(B[c], st.k3[c])
    end
    @. w.ptmp = full(pe, w.kp[3])
    _bpressure_rhs!(st.k4, w.kp[4], st.Btmp, w.ptmp, st, cycle, 4, h)
    for c = 1:3
        @. st.Btmp[c] = final(B[c], st.k1[c], st.k2[c], st.k3[c], st.k4[c])
        _validate_pressure_finite(st.Btmp[c], "evolving-pressure magnetic candidate")
    end
    @. w.ptmp = final(pe, w.kp[1], w.kp[2], w.kp[3], w.kp[4])
    _validate_evolving_pressure(w.ptmp, st.g; subcycle = cycle, stage = 5)
    _validate_flux_pressure(w.ptmp, st.model.closure)
    _validate_field_aligned_direction(st.model.closure, st.Btmp, T)
    for c = 1:3
        copyto!(B[c], st.Btmp[c])
    end
    copyto!(pe, w.ptmp)
    return nothing
end

# Serial and replicated MPI share preparation and every subcycle. Algebraic
# closures keep their pressure preparation and use the shared B-only RK stages.
function _advance_hybrid_fields!(st::HybridStepper{D,T}, dtT::T, NB::Integer) where {D,T}
    f, g = st.fields, st.g
    if _evolves_pressure(st.model.closure)
        _validate_pressure_finite(st.fn, "evolving-pressure midpoint density")
        for u in st.fui
            _validate_pressure_finite(u, "evolving-pressure midpoint ion velocity")
        end
        (_transports_electrons(st.model.closure) || st.model.closure isa EvolvingCGLElectrons) &&
            _validate_transport_density(st.fn, T(st.model.nfloor), "midpoint")
        _ohm_ninv!(f.ninv, st.fn, T(st.model.nfloor), f.floor_count)
        st.model.closure isa EvolvingCGLElectrons &&
            _validate_pressure_finite(f.ninv, "gyrotropic midpoint reciprocal density")
    elseif is_anisotropic(st.model.closure)
        _ohm_ninv!(f.ninv, st.fn, T(st.model.nfloor), f.floor_count)
    else
        _ohm_prep!(
            f.pe,
            f.gradp,
            f.ninv,
            st.fn,
            st.model.closure,
            T(st.model.nfloor),
            f.floor_count,
            g,
        )
        _find_resistivity!(st, st.fn, f.pe)
    end
    hb = dtT / NB
    _validate_conduction_substep(st, hb)
    if st.model.closure isa EvolvingCGLElectrons
        isfinite(hb) && hb > zero(T) ||
            throw(ArgumentError("gyrotropic RK4 requires a positive resolved substep"))
        report = _GyrotropicLedger()
        for _ = 1:NB
            report = _add_gyrotropic_ledgers(report, _rk4_gyrotropic!(st, hb))
        end
        return report
    end
    closure = st.model.closure
    if closure isa _FaceFluxTransportClosure && _face_conduction_active(closure)
        receipt = _FaceConductionReceipt()
        for cycle = 1:NB
            pre = _face_conduction_half!(st, hb, closure, g)
            _rk4_Bp!(st, hb, cycle)
            post = _face_conduction_half!(st, hb, closure, g)
            receipt = _add_face_conduction(receipt, _add_face_conduction(pre, post))
        end
        return receipt
    end
    for cycle = 1:NB
        if _evolves_pressure(st.model.closure)
            _rk4_Bp!(st, hb, cycle)
        else
            _rk4_B!(st, hb)
        end
    end
    return nothing
end

function _validated_step_dt(
    ::Type{T},
    dt::Real,
    NB::Integer;
    min_NB::Integer,
    name::AbstractString,
) where {T}
    NB >= min_NB ||
        throw(ArgumentError("$name requires NB >= $min_NB magnetic subcycles (got $NB)"))
    dtT = _require_resolved_dt(name, _validated_nonnegative_dt(T, dt; name))
    # Callers already guard lost zero steps with model-specific errors.
    # Check a nonzero result that rounded up across the half-step limit.
    iszero(dtT) || _require_original_dt(name, dtT, dt)
    # BigInt promotes dt/NB to BigFloat. Check the quotient used by the
    # field kernels before a particle push can change the state.
    cycles = _require_positive_intlike("NB", NB)
    iszero(dtT) ||
        !iszero(dtT / cycles) ||
        throw(
            ArgumentError(
                "$name magnetic substep dt/NB must remain nonzero at grid precision; reduce NB or increase dt",
            ),
        )
    return dtT
end

function _magnetic_step_inputs(::Type{T}, dt, NB; min_NB, name) where {T}
    h = _validated_step_dt(T, dt, NB; min_NB, name)
    _particle_stored_zero(h) &&
        !_particle_stored_zero(dt) &&
        throw(ArgumentError("$name nonzero dt must survive conversion to grid precision"))
    return h, Int(NB)
end

# One-time leapfrog priming. The loaded velocity is the physical v^0, but the leapfrog Boris push
# expects v^{-1/2}; push v back a half step v^{-1/2} = v^0 − (dt/2)·a^0 (forward-Euler, with
# a^0 = qm(E^0 + v^0×B^0) from the just-gathered fields) so the first Boris kick is centred at
# t=0. Applied once (first step after init!) — a one-time O(dt²) IC correction that restores the
# documented 2nd-order accuracy for a real init!+step! run (verified: end-to-end rate 1 → 2).
# `rel=true` (relativistic push, works in momentum u=γv) backs up MOMENTUM: u^{-1/2}=γ^0 v^0 − h·a^0,
# v^{-1/2}=u^{-1/2}/γ(u); the default non-relativistic path is byte-identical for the hybrid callers.
# Well-conditioned outputs keep this native order; ill-conditioned or range-flagged IEEE back-ups
# use the repair/publication tier, and a backed-up velocity that exceeds the type throws an ArgumentError
# (kinematics_range.jl).
@inline function _prime_leapfrog!(
    v,
    Ep,
    Bp,
    factor,
    h,
    np,
    rel::Bool = false,
    c = one(eltype(v[1])),
)
    T = eltype(v[1])
    if rel
        _prime_leapfrog_loop!(v, Ep, Bp, factor, h, np, c, Val(true), Val(true))
    else
        qm = _boris_native_factor(factor)
        storage_safe = !(T <: _RangeGuardedFloat) || _euler_batch_storage_safe(v, v, Ep, Bp)
        scales = _euler_batch_scales(v, Ep, Bp, h * qm, 1:np, T)
        if storage_safe && _euler_batch_certificate(h, factor, h * qm, scales...)
            _prime_leapfrog_loop!(v, Ep, Bp, factor, h, np, c, Val(false), Val(false))
        else
            _prime_leapfrog_loop!(v, Ep, Bp, factor, h, np, c, Val(false), Val(true))
        end
    end
    return v
end

function _prime_leapfrog_loop!(
    v,
    Ep,
    Bp,
    factor,
    h,
    np,
    c,
    ::Val{rel},
    ::Val{guard},
) where {rel,guard}
    vx, vy, vz = v
    T = eltype(vx)
    qm = _boris_native_factor(factor)
    ex, ey, ez = Ep
    bx, by, bz = Bp
    if rel # Always guarded.
        # Cache the coefficient equality only if a particle needs cold priming.
        exact_coefficient = nothing
        c2 = c * c
        o = one(c)
        @inbounds for p = 1:np
            v0x, v0y, v0z = vx[p], vy[p], vz[p]
            βx = v0x / c
            βy = v0y / c
            βz = v0z / c
            β2 = βx * βx + βy * βy + βz * βz
            _subluminal_velocity_supported((v0x, v0y, v0z), c, β2) || throw(
                ArgumentError(
                    "_prime_leapfrog!: input velocity must be finite and satisfy |v| < c",
                ),
            )
            g0, gap_resolved = _conditioned_lorentz_factor((v0x, v0y, v0z), c, β2)
            e = (ex[p], ey[p], ez[p])
            b = (bx[p], by[p], bz[p])
            ax = qm * (e[1] + (v0y * b[3] - v0z * b[2]))
            ay = qm * (e[2] + (v0z * b[1] - v0x * b[3]))
            az = qm * (e[3] + (v0x * b[2] - v0y * b[1]))
            g = (g0 * v0x, g0 * v0y, g0 * v0z)
            k = (h * ax, h * ay, h * az)
            umx = g[1] - k[1]
            umy = g[2] - k[2]
            umz = g[3] - k[3]
            gm = sqrt(o + (umx * umx + umy * umy + umz * umz) / c2)
            primed = (umx / gm, umy / gm, umz / gm)
            if !_rel_prime_in_range(primed, g, k, gm, h, factor, c2, gap_resolved) ||
               !_supported_relativistic_output(primed, c)
                if T <: _RangeGuardedFloat
                    exact_coefficient === nothing &&
                        (exact_coefficient = _rel_prime_exact_coefficient(factor))
                    primed = _rel_prime_repair(
                        primed,
                        (v0x, v0y, v0z),
                        e,
                        b,
                        factor,
                        h,
                        c,
                        exact_coefficient,
                    )
                end
            end
            primed = _publish_relativistic_velocity(
                primed,
                c,
                "_prime_leapfrog!",
                (v0x, v0y, v0z, e..., b..., _boris_factor_operands(factor)..., h, c),
                p,
            )
            vx[p], vy[p], vz[p] = primed
        end
    else
        hq = h * qm
        @inbounds for p = 1:np
            u = (vx[p], vy[p], vz[p])
            e = (ex[p], ey[p], ez[p])
            b = (bx[p], by[p], bz[p])
            vx[p], vy[p], vz[p] =
                guard ? _euler_kick(u, e, b, h, factor, hq, Val(:prime)) :
                first(_euler_kick_parts(u..., e..., b..., hq, Val(:prime)))
        end
    end
    return v
end

# The electric field that pushes the ions: the first-step priming, every Boris kick and the
# endpoint predictor gather it. The full E drives Faraday's law and diagnostics. It contains
# R = ηJ − ηH∇²J, the friction force on the electrons per charge. The ions feel the opposite
# friction, which cancels R in their force and leaves E − R. Then the total force density
# J×B − ∇·P_e is a divergence, and the total momentum does not change.
# Transport closures carry this field in arrays of their own, which only HybridStepper owns;
# CAM-CL rejects them on construction. For the other closures it follows from E and from the
# current of the same Ohm's law, and Escr, the scratch of the magnetic substeps, holds it. Call
# this once for all populations, and then `_population_field` for each one, because several
# species have different friction.
_particle_electric_field(st) =
    st.friction === nothing ? _particle_electric_field(st, st.model.closure) : st.fields.E
function _particle_electric_field(st, ::ElectronClosure)
    f = st.fields
    _has_resistive_field(st.model, eltype(f.n)) || return f.E
    return _remove_resistive_field!(st.Escr, f.E, f.J, f.lapJ, st.model)
end
_particle_electric_field(st::HybridStepper, ::_ScalarTransportClosure) = st.pressure_work.Eforce

function _carried_ohms_law!(st)
    _carried_ohms_law!(st, st.model.closure)
    if st.friction !== nothing
        # The other closures have just done this.
        _transports_electrons(st.model.closure) && _find_resistivity!(st, st.fields.n, st.fields.pe)
        common = _resistive_field!(st.Escr, st, st.model.closure)
        _carry_friction!(st.friction, common, st.fields.J, st.fields.n, st.model.η)
        st.friction.carries_field = _carries_friction_field(st.model)
    end
    # The friction needs the field of the common law, to which transport adds this part last.
    if _transports_electrons(st.model.closure)
        f = st.fields
        _add_friction_field!(f.E, f.J, st.friction)
        _add_viscosity!(f.E, st.friction, st.model, f.ui, f.J, f.ninv, st.g)
    end
    return nothing
end
_carried_ohms_law!(st, ::ElectronClosure) =
    _friction_ohms_law!(st.fields, st.model, st.g, st.friction)
_carried_ohms_law!(st::HybridStepper, ::_ScalarTransportClosure) =
    _carried_transport_ohms_law!(st.fields, st.pressure_work, st.model, st.g)
# The grid field is abstractly typed; passing the mutable workspace instead of
# its force tuple keeps that dynamic call boundary free of a boxed argument.
_carried_transport_ohms_law!(f, w, model, g) = _transport_ohms_law!(f, w.Eforce, model, g)

# Forward half-kick predictor v^{n+1/2} → v^{n+1} into `vp`, from particle-gathered E, B.
# Range handling as in _prime_leapfrog!; a predicted velocity that exceeds the type stays ±Inf.
@inline function _predict_half_kick!(vp, v, Ep, Bp, factor, h, np)
    qm = _boris_native_factor(factor)
    hq = h * qm
    storage_safe = !(typeof(hq) <: _RangeGuardedFloat) || _euler_batch_storage_safe(vp, v, Ep, Bp)
    scales = _euler_batch_scales(v, Ep, Bp, hq, 1:np, typeof(hq))
    if storage_safe && _euler_batch_certificate(h, factor, hq, scales...)
        _predict_half_kick_loop!(vp, v, Ep, Bp, factor, h, np, Val(false))
    else
        _predict_half_kick_loop!(vp, v, Ep, Bp, factor, h, np, Val(true))
    end
    return vp
end

function _predict_half_kick_loop!(vp, v, Ep, Bp, factor, h, np, ::Val{guard}) where {guard}
    vx, vy, vz = v
    vpx, vpy, vpz = vp
    ex, ey, ez = Ep
    bx, by, bz = Bp
    hq = h * _boris_native_factor(factor)
    @inbounds for p = 1:np
        u = (vx[p], vy[p], vz[p])
        e = (ex[p], ey[p], ez[p])
        b = (bx[p], by[p], bz[p])
        vpx[p], vpy[p], vpz[p] =
            guard ? _euler_kick(u, e, b, h, factor, hq, Val(:predict)) :
            first(_euler_kick_parts(u..., e..., b..., hq, Val(:predict)))
    end
    return vp
end

# Re-center the carried E to integer level n+1. The E just computed in step 4 deposits u_i from
# the half-step velocity v^{n+1/2}, so the −u_i×B convection term lags by dt/2 — an O(dt) force
# error that makes the whole scheme 1st-order on magnetized problems. Predict v^{n+1} with a
# forward half-kick from the fresh E^{n+1}, B^{n+1}, re-deposit u_i^{n+1}, and recompute the
# carried E, restoring the documented CAM/CL 2nd-order accuracy (verified: magnetized temporal
# convergence rate 1 → 2). Unmagnetized behavior is unchanged (u_i drops out of Ohm's law when
# B=0). Generic over the stepper (HybridStepper/CAMCLStepper share Ep/Bp/vpred/work). No alloc.
function _hybrid_predictor_raw_moments!(st, ps::ParticleSet{D,T}, dtT::T) where {D,T}
    factor = _validated_boris_factor(ps)
    g = st.g
    field = _population_field(st, _particle_electric_field(st), 1)
    gather_vector!(st.Ep, field, ps, g, st.shape)   # E^{n+1} − R^{n+1}
    gather_vector!(st.Bp, st.fields.B, ps, g, st.shape)   # B^{n+1}
    _predict_half_kick!(st.vpred, ps.v, st.Ep, st.Bp, factor, dtT / 2, length(ps.weight))
    pspred = ParticleSet{D,T}(ps.x, st.vpred, ps.weight, ps.id, ps.tag, ps.q, ps.m)
    _deposit_density_momentum_moments!(st.fields.n, st.fields.ui, pspred, g, st.shape, st.work)
    _keep_species_moments!(st.friction, 1, st.fields.n, st.fields.ui, ps.q)
    return st
end

function _hybrid_predictor_raw_moments!(
    st,
    species::AbstractVector{<:ParticleSet{D,T}},
    dtT::T,
) where {D,T}
    f = st.fields
    electric = _particle_electric_field(st)
    _zero_ion_moments!(f.n, f.ui)
    offset = 0
    for (s, ps) in enumerate(species)
        n = nparticles(ps)
        ws = _hybrid_particle_workspace(st, (offset+1):(offset+n))
        gather_vector!(ws.Ep, _population_field(st, electric, s), ps, st.g, st.shape)
        gather_vector!(ws.Bp, f.B, ps, st.g, st.shape)
        _predict_half_kick!(ws.vpred, ps.v, ws.Ep, ws.Bp, _validated_boris_factor(ps), dtT / 2, n)
        predicted = ParticleSet{D,T}(ps.x, ws.vpred, ps.weight, ps.id, ps.tag, ps.q, ps.m)
        _accumulate_charge_moments!(f.n, f.ui, predicted, st.g, st.shape, st.fn, st.fui, ws.work)
        _keep_species_moments!(st.friction, s, st.fn, st.fui, ps.q)
        offset += n
    end
    return st
end

function _recenter_carried_E!(st, ps, dtT)
    _hybrid_predictor_raw_moments!(st, ps, dtT)
    _normalize_ion_moments!(st.fields.n, st.fields.ui, eltype(st.fields.n)(st.model.nfloor))
    _mix_friction!(st.friction, _mixed_resistivity(st.model))
    _carried_ohms_law!(st)
    return st
end

# Kick and drift of one population; `guard` selects the guarded (true) or the
# native historical (false) evaluation.
function _hybrid_kick_drift!(ps::ParticleSet{D,T}, ws, factor, dtT, kick_dt, guard::Val) where {D,T}
    h = dtT / 2
    vx, vy, vz = ps.v
    @inbounds for p in eachindex(ps.weight)
        nx, ny, nz = _kick_eval(
            guard,
            vx[p],
            vy[p],
            vz[p],
            ws.Ep[1][p],
            ws.Ep[2][p],
            ws.Ep[3][p],
            ws.Bp[1][p],
            ws.Bp[2][p],
            ws.Bp[3][p],
            factor,
            kick_dt,
        )
        vx[p] = nx
        vy[p] = ny
        vz[p] = nz
        for d = 1:D
            ws.xmid[d][p] = _coordinate_eval(guard, ps.x[d][p], ps.v[d][p], h)
            ps.x[d][p] = _coordinate_eval(guard, ps.x[d][p], ps.v[d][p], dtT)
        end
    end
    return ps
end

# Shared gather/prime/kick/drift kernel. Fields stay fixed across populations.
function _push_hybrid_population!(
    st,
    ws,
    electric,
    ps::ParticleSet{D,T},
    dtT::T,
    kick_dt::T,
    prime::Bool,
) where {D,T}
    factor = _validated_boris_factor(ps)
    qm = _boris_native_factor(factor)
    h = dtT / 2
    gather_vector!(ws.Ep, electric, ps, st.g, st.shape)
    gather_vector!(ws.Bp, st.fields.B, ps, st.g, st.shape)
    return _push_hybrid_gathered!(ps, ws, factor, qm, h, dtT, kick_dt, prime, st.g.L)
end

# Fields have already been gathered; preserve the common prime/kick/drift map.
function _push_hybrid_gathered!(
    ps::ParticleSet{D,T},
    ws,
    factor,
    qm,
    h,
    dtT,
    kick_dt,
    prime::Bool,
    L,
) where {D,T}
    prime && _prime_leapfrog!(ps.v, ws.Ep, ws.Bp, factor, h, length(ps.weight))
    hk = qm * kick_dt / 2
    scales = _boris_batch_scales(ps.v, ws.Ep, ws.Bp, hk, eachindex(ps.weight))
    kick, vbound = _boris_batch_admission(ps, hk, factor, kick_dt, scales...)
    if kick && _coordinate_batch_certified(ps, _coordinate_batch_max(ps.x, T), dtT, vbound)
        _hybrid_kick_drift!(ps, ws, factor, dtT, kick_dt, Val(false))
    else
        _hybrid_kick_drift!(ps, ws, factor, dtT, kick_dt, Val(true))
    end
    lo = ntuple(_ -> zero(T), D)
    apply_periodic!(ps, lo, L)
    midpoint = ParticleSet{D,T}(ws.xmid, ps.v, ps.weight, ps.id, ps.tag, ps.q, ps.m)
    apply_periodic!(midpoint, lo, L)
    return midpoint
end

function _push_hybrid_midpoint_raw_moments!(
    st,
    ps::ParticleSet{D,T},
    dtT::T,
    kick_dt::T,
    prime::Bool = st.step[] == 0,
) where {D,T}
    # The particle kernels compile slowly. They get only the arrays instead of the stepper, so
    # that all electron closures share one compiled version.
    ws = (Ep = st.Ep, Bp = st.Bp, xmid = st.xmid)
    field = _population_field(st, _particle_electric_field(st), 1)
    midpoint = _push_hybrid_population!(st, ws, field, ps, dtT, kick_dt, prime)
    _deposit_density_momentum_moments!(st.fn, st.fui, midpoint, st.g, st.shape, st.work)
    _keep_species_moments!(st.friction, 1, st.fn, st.fui, ps.q)
    return st
end

function _push_hybrid_midpoint_raw_moments!(
    st,
    species::AbstractVector{<:ParticleSet{D,T}},
    dtT::T,
    kick_dt::T,
    prime::Bool = st.step[] == 0,
) where {D,T}
    electric = _particle_electric_field(st)
    _zero_ion_moments!(st.fn, st.fui)
    offset = 0
    for (s, ps) in enumerate(species)
        n = nparticles(ps)
        ws = _hybrid_particle_workspace(st, (offset+1):(offset+n))
        field = _population_field(st, electric, s)
        midpoint = _push_hybrid_population!(st, ws, field, ps, dtT, kick_dt, prime)
        _accumulate_charge_moments!(
            st.fn,
            st.fui,
            midpoint,
            st.g,
            st.shape,
            st.fields.n,
            st.fields.ui,
            ws.work,
        )
        _keep_species_moments!(st.friction, s, st.fields.n, st.fields.ui, ps.q)
        offset += n
    end
    return st
end

function _push_hybrid_midpoint_moments!(st, ps, dtT, kick_dt, prime = st.step[] == 0)
    _push_hybrid_midpoint_raw_moments!(st, ps, dtT, kick_dt, prime)
    _normalize_ion_moments!(st.fn, st.fui, eltype(st.fn)(st.model.nfloor))
    _mix_friction!(st.friction, _mixed_resistivity(st.model))
    return st
end

"""
    step!(stepper, ps, dt; NB=1)
    step!(stepper, species::AbstractVector, dt; NB=1)

Advance the plasma one timestep `dt` with `NB` magnetic subcycles (periodic box).
The count must fit in `Int`. A nonzero interval must remain nonzero at grid
precision, including after division by the subcycle count.
The particle kick spans the previous and next half-time levels when `dt` changes;
positions, the magnetic field and evolving pressure advance by the requested
`dt` to integer time; particle velocity remains at its half-time level.
Collection calls push every ion population with its own charge-to-mass ratio;
one field update uses their combined charge-weighted midpoint moments.

With [`EvolvingElectrons`](@ref), pressure and B advance through the same RK4
stages with frozen midpoint ion moments. This closure requires an ideal massless
model. Pressure must remain finite and nonnegative at every stage; a rejected
step restores particles, public fields and clocks, preserving their array
identities. There is no pressure clipping. Choose a smaller timestep or improve
spatial resolution when a pressure stage is rejected. A zero timestep changes
nothing, including invalid input pressure. Private work arrays are scratch.

[`TransportElectrons`](@ref) shares these stages and adds `ηJ−ηH∇²J` and
matching positive Ohmic/hyperresistive heat; ions use the carried ideal force
`E_force`. The midpoint, endpoint and predictor densities must
stay finite and at least `nfloor`, and the transaction also restores the
carried force. [`ConductingElectrons`](@ref) adds constant isotropic conduction
of original stage pressure/density quotients, with its scoped pure-conduction timestep
guard and the same pressure rejection/rollback contract.
[`FieldAlignedConductingElectrons`](@ref) uses the actual B at each stage for
tensor conduction with diagonal Nyquist complements and the same complete-rate
and phase transaction. Its pure-conduction guard does not establish combined
varying-field/advection/RK stability or positivity.

A nonzero `dt` below `2*floatmin(T)` throws an `ArgumentError` before any state
changes. Particle kicks, priming, predictor and drifts follow the normwise range
contract of [`boris_kick`](@ref).
"""
function step!(
    st::HybridStepper{D,T},
    ps::_HybridPopulations{D,T},
    dt::Real;
    NB::Integer = 1,
) where {D,T}
    dtT, cycles = _magnetic_step_inputs(T, dt, NB; min_NB = 1, name = "step!")
    iszero(dtT) && return st        # dt=0 is a true no-op: advance nothing, and (critically) do
    #                                 NOT consume the step==0 one-time leapfrog-priming guard.
    return _step_hybrid!(st, ps, dtT, cycles, nothing)
end

# Split sources act after the field advance and before the carried electric build.
@inline _apply_hybrid_source!(::Nothing, ps, dtT) = nothing

_validate_hybrid_thermal_boundary(st, ::ElectronClosure) = _validate_gyrotropic_boundary(st)
function _validate_hybrid_thermal_boundary(st, c::_FaceFluxTransportClosure)
    _validate_face_history(_face_conduction_history(st), st.step[], c)
    return nothing
end

_prepare_hybrid_initial_history(st, ::ElectronClosure) = _prepare_gyrotropic_initial_history(st)
function _prepare_hybrid_initial_history(st, ::_FaceFluxTransportClosure)
    empty = _FaceConductionReceipt()
    return _FaceConductionHistory(0, empty, empty)
end

_prepare_hybrid_field_history(st, receipt, step, ::ElectronClosure) =
    _prepare_gyrotropic_step_history(st, receipt, step)
function _prepare_hybrid_field_history(st, receipt, step, closure::_FaceFluxTransportClosure)
    old = _face_conduction_history(st)
    last = receipt === nothing ? _FaceConductionReceipt() : receipt
    history = _FaceConductionHistory(step, last, _add_face_conduction(old.cumulative, last))
    _validate_face_history(history, step, closure)
    return history
end

_publish_hybrid_thermal_history!(st, history) = _publish_gyrotropic_history!(st, history)
function _publish_hybrid_thermal_history!(st, history::_FaceConductionHistory)
    st.pressure_work.conduction.history[] = history
    return nothing
end

"""
    face_flux_conduction_diagnostics(st::HybridStepper)

Return detached last-step and cumulative receipts for the conduction half maps
that were actually applied. The energy term is the signed storage defect of
the conservative subflows. Entropy bounds accumulate only maps whose stored
pressure is positive at both endpoints. Cold-front warming, transitions to
finite entropy, and proven negative finite entropy changes have separate counts.
"""
function face_flux_conduction_diagnostics(st::HybridStepper)
    c = st.model.closure
    c isa _FaceFluxTransportClosure ||
        throw(ArgumentError("face conduction diagnostics require a face flux-limited closure"))
    history = _face_conduction_history(st)
    _validate_face_history(history, st.step[], c)
    result = (
        scope = :accepted_conduction_half_maps,
        time = st.time[],
        step = st.step[],
        last = deepcopy(_face_conduction_diagnostics(history.last)),
        cumulative = deepcopy(_face_conduction_diagnostics(history.cumulative)),
    )
    c isa JointFaceFluxLimitedConductingElectrons || return result
    return merge(result, (saturation_scope = :joint_directional_donor,))
end

# Body of `step!` for a validated nonzero `dtT`. A source sees positions and B at
# n+1 and velocities at n+1/2; the carried E^{n+1} is then formed from its result.
function _step_hybrid!(
    st::HybridStepper{D,T},
    ps::_HybridPopulations{D,T},
    dtT::T,
    NB::Integer,
    source,
    from_integer::Bool = false,
) where {D,T}
    _validate_hybrid_clock_phase(st.time[], st.step[], st.last_dt[])
    next_time, next_step = _validated_step_clock(st.time[], st.step[], dtT)
    count = _validate_hybrid_species(ps)
    _validate_pressure_step_state(st, ps)
    _validate_hybrid_thermal_boundary(st, st.model.closure)
    friction = st.friction
    _save_pressure_transaction!(st, ps)
    completed = false
    try
        _prepare_friction!(st, ps)
        _resize_hybrid_particle_workspaces!(st, count)
        g = st.g
        h = dtT / 2
        # A synchronized opening already supplied physical velocities at t^n.
        # Only the forward half kick remains, including on the first step.
        prime = !from_integer && st.step[] == 0
        kick_dt = from_integer ? h : (prime ? dtT : st.last_dt[] / 2 + h)
        # 1–2. Push populations and combine all frozen n+1/2 charge moments.
        _push_hybrid_midpoint_moments!(st, ps, dtT, kick_dt, prime)
        thermal = _advance_hybrid_fields!(st, dtT, NB)
        _apply_hybrid_source!(source, ps, dtT)
        _validate_flux_pressure(st.fields.pe, st.model.closure)

        # 4. recompute carried E = E^{n+1} (n^{n+1}, u_i^{n+1/2}, B^{n+1}), then re-center u_i to n+1
        #    via a predictor half-kick so the carried E is 2nd-order accurate (see _recenter_carried_E!).
        _hybrid_integer_moments!(st, ps)
        _carried_ohms_law!(st)
        _recenter_carried_E!(st, ps, dtT)
        _validate_pressure_electric!(st)
        history = _prepare_hybrid_field_history(st, thermal, next_step, st.model.closure)
        _publish_hybrid_thermal_history!(st, history)

        st.time[] = next_time
        st.step[] = next_step
        st.last_dt[] = dtT
        completed = true
        return st
    finally
        completed || _restore_pressure_transaction!(st, ps, friction)
    end
end

# ---------------------------------------------------------------- diagnostics

# The scalar component and budget share the same reduction. A compile-time
# request retains its enclosure only for composition; public scalar arithmetic
# and the returned component value do not change.
@inline _energy_result(value, lower, upper, ::Val{false}) = value
@inline _energy_result(value, lower, upper, ::Val{true}) = (; value, lower, upper)
@inline _energy_unknown(value, state) = _energy_result(value, NaN, NaN, state)
@inline _energy_zero(value, state) = _energy_result(value, 0.0, 0.0, state)
@inline function _energy_rounded(value, state::Val{State}) where {State}
    State || return value
    return _energy_result(value, Float64(prevfloat(value)), Float64(nextfloat(value)), state)
end

@inline function _energy_reduction_interval(value::T, absolute, count::Int128, p::Int) where {T}
    isfinite(value) && isfinite(absolute) || return (-Inf, Inf)
    # Each exact/rounded normal factor lies between 1-u and 1+u.
    # The exact sum has relative bound gamma_k=k*u/(1-k*u). Bounding its
    # absolute sum by the rounded positive evaluation gives k*u/(1-2*k*u).
    # Beyond k*u <= 1/4, log2((1+u)/(1-u)) <= 4u gives a scalable bound.
    k = max(count, Int128(1))
    delta = ldexp(nextfloat(Float64(k)), -p)
    magnitude = Float64(absolute)
    if delta <= 1 / 4
        # (1+4delta)(1-2delta) >= 1 on this interval, so this polynomial
        # bounds delta/(1-2delta) without a division.
        factor = nextfloat(delta * nextfloat(1.0 + 4delta))
    else
        shift = cld(k, Int128(1) << (p - 2))
        shift <= 1023 || return (-Inf, Inf)
        factor = ldexp(1.0, Int(shift))
    end
    error = nextfloat(nextfloat(factor * magnitude) + Float64(nextfloat(zero(T))))
    return prevfloat(Float64(value) - error), nextfloat(Float64(value) + error)
end

@inline function _energy_positive_interval(value::T, count::Int128, p::Int) where {T}
    # For k*u <= 1/8 the reduction allowance k*u/(1-2k*u) is at
    # most 4k*u/3. Use 2k*u (exactly k*eps(T)) away from the range
    # edges. With k >= 6 the spare 2k*u/3 covers the least subnormal
    # (<= u*|value|/2 here) and rounding the radius and both endpoints
    # in Float64. The same symmetric bound works for negative weights.
    if T <: Union{Float32,Float64} &&
       p == precision(T) &&
       6 <= count <= (Int128(1) << (p - 3)) &&
       4 * floatmin(T) <= abs(value) <= floatmax(T) / 2
        center = Float64(value)
        radius = (Float64(Int64(count)) * Float64(eps(T))) * abs(center)
        return center - radius, center + radius
    end
    return _energy_positive_interval_wide(value, count, p)
end

function _energy_positive_interval_wide(value::T, count::Int128, p::Int) where {T}
    k = max(count, Int128(1))
    if ldexp(nextfloat(Float64(k)), -p) > 1 / 4 && isfinite(value)
        shift = cld(k, Int128(1) << (p - 2))
        shift <= 1023 || return value < 0 ? (-Inf, 0.0) : (0.0, Inf)
        allowance = Float64(nextfloat(zero(T)))
        lower = max(0.0, prevfloat(ldexp(abs(Float64(value)), -Int(shift)) - allowance))
        upper = nextfloat(ldexp(abs(Float64(value)), Int(shift)) + allowance)
        return value < 0 ? (-upper, -lower) : (lower, upper)
    end
    lower, upper = _energy_reduction_interval(value, abs(value), count, p)
    if value > 0
        lower = max(0.0, lower)
    elseif value < 0
        upper = min(0.0, upper)
    end
    return lower, upper
end

function _kinetic_integral_result(
    species,
    value::T,
    count,
    positive,
    negative,
    ::Val{State},
) where {T,State}
    State || return value
    if !(positive && negative)
        lower, upper = _energy_positive_interval(value, count + 8, precision(T))
    else
        absolute = _kinetic_energy_absolute(species, T)
        lower, upper = _energy_reduction_interval(value, absolute, count + 8, precision(T))
    end
    return _energy_result(value, lower, upper, Val(true))
end

# Carry the already validated grid-precision gamma into complete composition.
@inline _energy_pressure_result(value, gamma, ::Val{false}) = value
@inline _energy_pressure_result(value, gamma, ::Val{true}) = merge(value, (; gamma))

@inline _kinetic_factor_certified(value, lower, upper) =
    iszero(value) | ((lower <= abs(value)) & (abs(value) <= upper))

function _kinetic_energy_bounds(::Type{T}, count::Int128) where {T}
    count_bits = count <= 1 ? 0 : 128 - leading_zeros(count - 1)
    upper = fld(exponent(floatmax(T)) - count_bits - 4, 4)
    positive = min(upper, fld(-exponent(floatmin(T)) - 1, 4))
    mixed = min(upper, fld(-exponent(floatmin(T)) - 4precision(T) + 3, 4))
    positive_bounds =
        positive < 0 ? (T(Inf), zero(T)) : (ldexp(one(T), -positive), ldexp(one(T), positive))
    mixed_bounds = mixed < 0 ? (T(Inf), zero(T)) : (ldexp(one(T), -mixed), ldexp(one(T), mixed))
    return (positive_bounds..., mixed_bounds...)
end

# One ordinary reduction owns scalar and collection arithmetic. Certificates
# exclude intermediate range loss; uncertain finite cases use one complete sum.
function _kinetic_energy_probe(ps::ParticleSet{D,T}, bounds, ::Val{check}) where {D,T,check}
    positive_ok = mixed_ok = true
    has_positive = has_negative = false
    vx, vy, vz = ps.v
    if check
        lo, hi, mixed_lo, mixed_hi = bounds
        positive_ok = _kinetic_factor_certified(ps.m, lo, hi)
        mixed_ok = _kinetic_factor_certified(ps.m, mixed_lo, mixed_hi)
        nonzero_mass, negative_mass = !iszero(ps.m), signbit(ps.m)
        # Boolean reductions may vectorize; the floating reduction below keeps
        # its original order. All inputs are read-only, including shared views.
        @inbounds @simd for p in eachindex(ps.weight)
            w, x, y, z = ps.weight[p], vx[p], vy[p], vz[p]
            positive_ok &=
                _kinetic_factor_certified(w, lo, hi) &
                _kinetic_factor_certified(x, lo, hi) &
                _kinetic_factor_certified(y, lo, hi) &
                _kinetic_factor_certified(z, lo, hi)
            mixed_ok &=
                _kinetic_factor_certified(w, mixed_lo, mixed_hi) &
                _kinetic_factor_certified(x, mixed_lo, mixed_hi) &
                _kinetic_factor_certified(y, mixed_lo, mixed_hi) &
                _kinetic_factor_certified(z, mixed_lo, mixed_hi)
            contributes = nonzero_mass & !iszero(w) & !(iszero(x) & iszero(y) & iszero(z))
            same_sign = negative_mass == signbit(w)
            has_positive |= contributes & same_sign
            has_negative |= contributes & !same_sign
        end
    end
    s = zero(T)
    @inbounds for p in eachindex(ps.weight)
        s += ps.weight[p] * (vx[p]^2 + vy[p]^2 + vz[p]^2)
    end
    return (T(0.5) * ps.m * s, positive_ok, mixed_ok, has_positive, has_negative)
end

@inline function _kinetic_normal_product(a::T, b::T, product::T) where {T}
    # A rounded value at floatmin can have a subnormal exact product. The
    # factor of two certifies the exact product's normal range as well.
    return isfinite(product) && (iszero(a) || iszero(b) || abs(product) >= T(2) * floatmin(T))
end

function _kinetic_energy_absolute_probe(species, ::Type{T}, ::Val{check}) where {T,check}
    absolute = zero(T)
    normal = true
    for ps in species
        sum_abs = zero(T)
        vx, vy, vz = ps.v
        @inbounds for p in eachindex(ps.weight)
            x, y, z = vx[p], vy[p], vz[p]
            x2, y2, z2 = x^2, y^2, z^2
            speed2 = x2 + y2 + z2
            weight = abs(ps.weight[p])
            weighted = weight * speed2
            if check
                normal &=
                    _kinetic_normal_product(x, x, x2) &&
                    _kinetic_normal_product(y, y, y2) &&
                    _kinetic_normal_product(z, z, z2) &&
                    isfinite(speed2) &&
                    _kinetic_normal_product(weight, speed2, weighted)
            end
            sum_abs += weighted
        end
        mass = abs(ps.m)
        half_mass = T(0.5) * mass
        contribution = half_mass * sum_abs
        if check
            normal &=
                isfinite(sum_abs) &&
                _kinetic_normal_product(T(0.5), mass, half_mass) &&
                _kinetic_normal_product(half_mass, sum_abs, contribution)
        end
        absolute += contribution
    end
    return absolute, normal && isfinite(absolute)
end

_kinetic_energy_absolute(species, ::Type{T}) where {T} =
    first(_kinetic_energy_absolute_probe(species, T, Val(false)))

# Wide-certified factors keep products normal. Subnormal additions are exact
# on the minimum-subnormal lattice. A contribution has at most count+4 rounded
# operations; the positive absolute evaluation has the same bound.
function _kinetic_energy_error_bound(absolute::T, count::Int128) where {T}
    k = count + 4
    k <= Int128(1) << (precision(T) - 2) || return T(Inf)
    delta = ldexp(T(k), -precision(T))
    factor = nextfloat(delta / (one(T) - T(2) * delta))
    return nextfloat(factor * absolute)
end

function _kinetic_energy_normal_certified(species, value::T, count::Int128) where {T}
    count + 4 <= Int128(1) << (precision(T) - 2) || return false
    absolute = _kinetic_energy_absolute(species, T)
    error = _kinetic_energy_error_bound(absolute, count)
    return prevfloat(abs(value) - error) >= floatmin(T)
end

# Direct product checks cover ordinary inputs outside the uniform factor box.
# Signed population products can underflow through cancellation. Their combined
# propagated rounding error is at most 2*count*qmin/3 under the same count limit;
# count*qmin is exactly representable and gives a conservative extra allowance.
function _kinetic_energy_operations_certified(species, value::T, count::Int128) where {T}
    count + 4 <= Int128(1) << (precision(T) - 2) || return false
    absolute, normal = _kinetic_energy_absolute_probe(species, T, Val(true))
    normal || return false
    error = nextfloat(_kinetic_energy_error_bound(absolute, count) + T(count) * nextfloat(zero(T)))
    return prevfloat(abs(value) - error) >= floatmin(T) && isfinite(nextfloat(abs(value) + error))
end

function _kinetic_energy_rational(species)
    total = zero(Rational{BigInt})
    for ps in species
        mass = _exact_rational(ps.m)
        iszero(mass) && continue
        total += mass * _weighted_speed_square_sum(ps.weight, ps.v) / 2
    end
    return total
end

_kinetic_energy_exact(species, ::Type{T}) where {T} =
    _from_exact(T, _kinetic_energy_rational(species))

function _kinetic_energy_checked(
    species,
    ::Type{T},
    ::Val{single},
    state::Val = Val(false),
) where {T,single}
    count = Int128(0)
    for ps in species
        # Both collection and population lengths fit Int; their complete
        # product fits Int128, including the largest 64-bit Int lengths.
        count += length(ps.weight)
    end
    bounds = _kinetic_energy_bounds(T, count)
    energy = zero(T)
    positive_ok = mixed_ok = true
    has_positive = has_negative = false
    for ps in species
        value, positive, mixed, plus, minus = _kinetic_energy_probe(ps, bounds, Val(true))
        energy = single ? value : energy + value
        positive_ok &= positive
        mixed_ok &= mixed
        has_positive |= plus
        has_negative |= minus
    end
    # Empty or identically zero contributions keep the ordinary signed zero.
    (iszero(count) || (!(has_positive || has_negative) && iszero(energy))) &&
        return _energy_zero(energy, state)
    (mixed_ok || (positive_ok && !(has_positive && has_negative))) &&
        return _kinetic_integral_result(species, energy, count, has_positive, has_negative, state)
    positive_ok &&
        _kinetic_energy_normal_certified(species, energy, count) &&
        return _kinetic_integral_result(species, energy, count, has_positive, has_negative, state)
    !positive_ok &&
        _kinetic_energy_operations_certified(species, energy, count) &&
        return _kinetic_integral_result(species, energy, count, has_positive, has_negative, state)
    finite = all(species) do ps
        isfinite(ps.m) && all(isfinite, ps.weight) && all(a -> all(isfinite, a), ps.v)
    end
    # Rational conversion is eligible only when every finite check is known true.
    return finite === true ? _energy_rounded(_kinetic_energy_exact(species, T), state) :
           _energy_unknown(energy, state)
end

"""
    kinetic_energy(ps) -> Real

Total ion kinetic energy `Σ_p ½ m w |v|²`. For Float16/32/64, range-sensitive
finite factors are retained through the complete expression before final
rounding. Inputs certified free of range loss keep their existing summation
order. Signed weights and masses are supported; nonfinite inputs retain their
arithmetic behavior.
"""
function kinetic_energy(ps::ParticleSet{D,T}) where {D,T}
    if T <: Union{Float16,Float32,Float64}
        return _kinetic_energy_checked((ps,), T, Val(true))
    end
    return first(_kinetic_energy_probe(ps, nothing, Val(false)))
end

"""
    kinetic_energy(species::AbstractVector) -> Real

Total kinetic energy of all populations; a typed empty collection contributes
zero. Range-sensitive finite Float16/32/64 inputs retain the whole collection
before rounding, including cancellation between overflowing population energies.
"""
function kinetic_energy(species::AbstractVector{<:ParticleSet{D,T}}) where {D,T}
    if T <: Union{Float16,Float32,Float64}
        return _kinetic_energy_checked(species, T, Val(false))
    end
    energy = zero(T)
    for ps in species
        energy += kinetic_energy(ps)
    end
    return energy
end

# Cold energy arithmetic retains all finite particle factors through final rounding.

function _relativistic_rational_sqrt(value::Rational{BigInt})
    n, d = numerator(value), denominator(value)
    sn, sd = isqrt(n), isqrt(d)
    return sn * sn == n && sd * sd == d ? sn // sd : nothing
end

function _combine_relativistic_radical!(
    radicands::Vector{Rational{BigInt}},
    coefficients::Vector{Rational{BigInt}},
    r::Rational{BigInt},
    a::Rational{BigInt},
)
    iszero(a) && return zero(Rational{BigInt})
    root = _relativistic_rational_sqrt(r)
    root === nothing || return a * root
    for i in eachindex(radicands)
        ratio_root = _relativistic_rational_sqrt(r / radicands[i])
        if ratio_root !== nothing
            coefficients[i] += a * ratio_root
            return zero(Rational{BigInt})
        end
    end
    push!(radicands, r)
    push!(coefficients, a)
    return zero(Rational{BigInt})
end

function _finish_relativistic_energy(
    ::Type{T},
    rational::Rational{BigInt},
    radicands,
    coefficients,
) where {T}
    active = findall(!iszero, coefficients)
    isempty(active) && return _from_exact(T, rational)
    bits = precision(T) + 16
    canonical = length(active) < 2
    while true
        scale = BigInt(1) << bits
        lower, upper = rational, rational
        for i in active
            r, a = radicands[i], coefficients[i]
            # floor(sqrt(r)*2^bits), obtained without a floating-point operation.
            root_floor = isqrt(div(numerator(r) << (2bits), denominator(r)))
            lo, hi = root_floor // scale, (root_floor + 1) // scale
            if a > 0
                lower += a * lo
                upper += a * hi
            else
                lower += a * hi
                upper += a * lo
            end
        end
        rounded_lower = _from_exact(T, lower)
        rounded_upper = _from_exact(T, upper)
        if isequal(rounded_lower, rounded_upper)
            return rounded_lower
        end
        if !canonical && (
            lower <= 0 <= upper ||
            rounded_lower == rounded_upper ||
            (isfinite(rounded_lower) && nextfloat(rounded_lower) == rounded_upper)
        )
            # Only exact zero or an exact rational midpoint can prevent eventual
            # agreement. Resolve square-class relations when the bounds have
            # narrowed to one rounding boundary or enclose zero, not for every
            # ordinary sum. BigFloat zero needs this explicit symbolic path.
            combined_r, combined_a = Rational{BigInt}[], Rational{BigInt}[]
            for i in active
                rational += _combine_relativistic_radical!(
                    combined_r,
                    combined_a,
                    radicands[i],
                    coefficients[i],
                )
            end
            radicands, coefficients = combined_r, combined_a
            active = findall(!iszero, coefficients)
            isempty(active) && return _from_exact(T, rational)
            canonical = true
        end
        bits *= 2
    end
end

# Component zero is kinetic energy; components 1:3 are physical momenta.
# Signed differences can include an exact field contribution before rounding.
function _relativistic_moment_exact(
    species,
    cT::T,
    ::Val{component},
    rational::Rational{BigInt} = zero(Rational{BigInt}),
    previous = (),
) where {T,component}
    c2 = _exact_rational(cT)^2
    radicands, coefficients = Rational{BigInt}[], Rational{BigInt}[]
    indices = Dict{Rational{BigInt},Int}()
    for (populations, sign) in ((species, 1), (previous, -1)), ps in populations
        mass = sign * _exact_rational(ps.m)
        for p in eachindex(ps.weight)
            all(isfinite(ps.v[d][p]) for d = 1:3) ||
                throw(ArgumentError("particle $p velocity must be finite"))
            velocity = ntuple(d -> _exact_rational(ps.v[d][p]), Val(3))
            v2 = sum(x -> x^2, velocity)
            v2 < c2 || throw(ArgumentError("particle $p has |v| ≥ c"))
            iszero(v2) && continue
            weighted_mass = mass * _exact_rational(ps.weight[p])
            a = weighted_mass * (component == 0 ? c2 : velocity[component])
            iszero(a) && continue
            component == 0 && (rational -= a)
            r = c2 / (c2 - v2)
            index = get(indices, r, 0)
            if index != 0
                coefficients[index] += a
            else
                root = _relativistic_rational_sqrt(r)
                if root === nothing
                    push!(radicands, r)
                    push!(coefficients, a)
                    indices[r] = length(radicands)
                else
                    rational += a * root
                end
            end
        end
    end
    return _finish_relativistic_energy(T, rational, radicands, coefficients)
end

function _kinetic_energy_relativistic_exact(ps::ParticleSet{D,T}, c::Real) where {D,T}
    cT = _require_finite_positive_real("c", c, T)
    return _relativistic_moment_exact((ps,), cT, Val(0))
end

@inline _relativistic_range_lost(value::T) where {T<:AbstractFloat} =
    !isfinite(value) | (!iszero(value) & (abs(value) < floatmin(T)))
@inline _relativistic_range_lost(value::Union{Float16,Float32,Float64}) =
    !isfinite(value) | issubnormal(value)
@inline _relativistic_product_lost(a, b, value) =
    _relativistic_range_lost(value) | (iszero(value) & !iszero(a) & !iszero(b))

# Nonfinite weights keep their original multiplication-before-division order.
# Only the uncertain norm and root are resolved from the exact stored components.
function _relativistic_beta_root(vx, vy, vz, c, particle)
    (isfinite(vx) && isfinite(vy) && isfinite(vz)) ||
        throw(ArgumentError("particle $particle velocity must be finite"))
    c2 = _exact_rational(c)^2
    v2 = _exact_rational(vx)^2 + _exact_rational(vy)^2 + _exact_rational(vz)^2
    v2 < c2 || throw(ArgumentError("particle $particle has |v| ≥ c"))
    ratio = (c2 - v2) / c2
    exact_root = _relativistic_rational_sqrt(ratio)
    T = typeof(c)
    root =
        exact_root === nothing ?
        _finish_relativistic_energy(T, zero(Rational{BigInt}), [ratio], [one(Rational{BigInt})]) :
        _from_exact(T, exact_root)
    return _from_exact(T, v2 / c2), root
end

@inline _relativistic_magnitude_certified(value, lower, upper) =
    iszero(value) | ((lower <= abs(value)) & (abs(value) <= upper))

function _relativistic_range_certificate(ps::ParticleSet{D,T}, c::T) where {D,T}
    T <: Union{Float32,Float64} || return false
    p = precision(T)
    nbits = ndigits(max(1, length(ps.weight)); base = 2)
    # Eight bits of slack bound the contribution lattice, partial sums and
    # final mass/c factor away from both normal-range limits.
    k = min(fld(-exponent(floatmin(T)) - p - 8, 8), fld(exponent(floatmax(T)) - p - nbits - 8, 4))
    k > 0 || return false
    lower, upper = ldexp(one(T), -k), ldexp(one(T), k)
    (
        _relativistic_magnitude_certified(c, lower, upper) &&
        _relativistic_magnitude_certified(ps.m, lower, upper)
    ) || return false
    vx, vy, vz = ps.v
    certified = true
    @inbounds @simd for i in eachindex(ps.weight)
        certified &=
            _relativistic_magnitude_certified(vx[i], lower, upper) &
            _relativistic_magnitude_certified(vy[i], lower, upper) &
            _relativistic_magnitude_certified(vz[i], lower, upper) &
            _relativistic_magnitude_certified(ps.weight[i], lower, upper)
    end
    return certified
end

"""
    kinetic_energy_relativistic(ps, c) -> Real

Total relativistic kinetic energy `Σ_p w m (γ_p − 1) c²` with
`γ_p = 1/√(1 − |v_p|²/c²)`, for `relativistic = true` EMPIC runs (`ParticleSet`
stores the velocity `v`; the relativistic pusher works in `u = γv` internally).
In the Newtonian limit `|v| ≪ c` this reduces to [`kinetic_energy`](@ref)`(ps)`
— the per-particle difference is `O(w m |v|⁴/c²)`, i.e. a relative `O(v²/c²)`.
Throws `ArgumentError` if any stored particle has `|v| ≥ c`, which cannot
represent a finite Lorentz factor. Uncertain comparisons use the exact stored
components; the pusher has a separate, narrower supported range. For finite mass
and weights, intermediate overflow or underflow triggers evaluation of the
complete weighted expression before final rounding. Ordinary inputs retain
their original arithmetic order at well-conditioned speeds. Faster IEEE
contributions retain historical values only within four adjacent spacings of a
certified physical enclosure; unresolved cases use the complete exact owner.
This point bound does not change the scalar summation order or certify a new
whole-sum accuracy bound. Signed and nonfinite factors remain visible.
"""
function kinetic_energy_relativistic(ps::ParticleSet{D,T}, c::Real) where {D,T}
    cT = _require_finite_positive_real("c", c, T)
    if _relativistic_range_certificate(ps, cT)
        return _kinetic_energy_relativistic(ps, cT, Val(false))
    end
    return _kinetic_energy_relativistic(ps, cT, Val(true))
end

"""
    kinetic_energy_relativistic(species::AbstractVector, c) -> Real

Whole-collection relativistic kinetic energy for CPU Float32/Float64 particles
with finite masses, weights and subluminal stored velocities. Signed finite
source factors retain their algebraic meaning; typed empty collections give zero.
Original factors share the certified moment and exact radical owners with
[`total_momentum_relativistic`](@ref). Velocities use their stored time level.
"""
function kinetic_energy_relativistic(
    species::AbstractVector{<:ParticleSet{D,T}},
    c::Real,
) where {D,T<:Union{Float32,Float64}}
    cT = _require_finite_positive_real("c", c, T)
    return first(_relativistic_particle_moments(species, cT))
end

# Retain the historical high-speed contribution only with a complete physical
# enclosure. Four adjacent T spacings is the point-retention contract; reference
# gamma and all subtraction/product residuals are included in the error ball.
function _relativistic_energy_contribution(native::T, velocity, c::T, weight::T) where {T}
    _boris_accuracy_mode() || return native, false
    iszero(weight) && return native, true
    all(_rel_prime_dd_operand, (velocity..., c, weight)) || return native, false
    gamma = _rel_prime_gamma_ball(velocity, c)
    physical = _rel_prime_ball_mul(
        _rel_prime_ball(weight),
        _rel_prime_ball_sub(gamma, _rel_prime_ball(1.0)),
    )
    _rel_prime_ball_valid(physical) || return native, false
    if isfinite(native)
        below, above = prevfloat(native), nextfloat(native)
        if isfinite(below) && isfinite(above)
            lower_spacing = Float64(native) - Float64(below)
            upper_spacing = Float64(above) - Float64(native)
            budget = ldexp(min(lower_spacing, upper_spacing), 2)
            difference = _rel_prime_ball_sub(physical, _rel_prime_ball(native))
            error = _eft_add_upper(_rel_prime_abs_upper(difference[1]), difference[2])
            isfinite(error) && error <= budget && return native, true
        end
    end
    return _rel_prime_round_cell(T, physical[1], physical[2])
end

function _kinetic_energy_relativistic(
    ps::ParticleSet{D,T},
    cT::T,
    ::Val{check_range},
) where {D,T,check_range}
    c2 = cT * cT
    finite_factors = !check_range || (isfinite(ps.m) && all(isfinite, ps.weight))
    if check_range && finite_factors && (_relativistic_range_lost(c2) || iszero(c2))
        return _kinetic_energy_relativistic_exact(ps, cT)
    end
    s = zero(T)
    range_lost = false
    checked = check_range
    vx, vy, vz = ps.v
    @inbounds for p in eachindex(ps.weight)
        x, y, z = vx[p], vy[p], vz[p]
        x2, y2, z2 = x * x, y * y, z * z
        v2 = x2 + y2 + z2
        # Resolve either side of the uncertain boundary. Rounded velocity
        # squares can falsely accept a superluminal stored tuple as well as
        # falsely reject a valid one. The pusher has a separate, narrower range.
        uncertain =
            _relativistic_range_lost(c2) ||
            iszero(c2) ||
            !isfinite(v2) ||
            v2 >= c2 ||
            c2 - v2 <= T(8) * eps(T) * c2
        if uncertain
            finite_factors && return _kinetic_energy_relativistic_exact(ps, cT)
            beta2, r = _relativistic_beta_root(x, y, z, cT, p)
        else
            beta2 = v2 / c2
            r = sqrt(one(T) - beta2)
        end
        if check_range
            range_lost |=
                _relativistic_product_lost(x, x, x2) |
                _relativistic_product_lost(y, y, y2) |
                _relativistic_product_lost(z, z, z2) |
                _relativistic_range_lost(beta2) |
                (iszero(beta2) & !iszero(v2))
        end
        weighted = ps.weight[p] * beta2
        denominator = r * (one(T) + r)
        native_contribution = weighted / denominator
        contribution = native_contribution
        high_speed = finite_factors && T <: _RangeGuardedFloat && !_lorentz_gap_in_range(beta2)
        if high_speed
            contribution, resolved =
                _relativistic_energy_contribution(native_contribution, (x, y, z), cT, ps.weight[p])
            resolved || return _kinetic_energy_relativistic_exact(ps, cT)
            checked = true
        end
        if checked
            range_lost |=
                _relativistic_product_lost(ps.weight[p], beta2, weighted) |
                _relativistic_range_lost(native_contribution) |
                (iszero(native_contribution) & !iszero(weighted)) |
                _relativistic_range_lost(contribution)
        end
        next_sum = s + contribution
        checked && (range_lost |= _relativistic_range_lost(next_sum))
        s = next_sum
    end
    mc2 = ps.m * c2
    value = mc2 * s
    if checked &&
       finite_factors &&
       (
           range_lost ||
           _relativistic_product_lost(ps.m, c2, mc2) ||
           _relativistic_product_lost(mc2, s, value)
       )
        return _kinetic_energy_relativistic_exact(ps, cT)
    end
    return value
end

"""
    magnetic_energy(B, g) -> Real

Magnetic energy `∫ ½|B|² dV` in normalized units. Finite Float32 fields use
certified wide accumulation and exact completion before rounding, sharing the
arithmetic owner of [`em_field_energy`](@ref). Other precisions retain their
ordinary summation order and range repair.
"""
function magnetic_energy(B::NTuple{3,<:Array{T,D}}, g::FourierGrid{D,T}) where {D,T}
    _require_grid_tuple(:B, B, g)
    if T === Float32
        value = _field_energy_float32((), B, 1.0, g.dx)
        value === nothing || return value
    end
    s = zero(T)
    minimum_b2 = T(Inf)
    @inbounds for c = 1:3, I in eachindex(B[c])
        value = B[c][I]
        square = value^2
        minimum_b2 = min(minimum_b2, ifelse(iszero(value), T(Inf), square))
        s += square
    end
    return _em_field_energy_finish((), B, one(T), g.dx, s, T(Inf), minimum_b2)
end

# For nonnegative inputs, a finite rounded sum is at least every input, hence
# the exact sum is at most count*pressure_sum. Numerator factors are bounded
# above by powers of two. The predecessor of rounded gamma-1 bounds its exact
# positive value from below. Int128 retains the sum of machine-sized exponents.
function _pressure_energy_upper_exponent(pressure_sum::T, γ::T, dx, count::Int) where {T}
    count_exponent = 8sizeof(Int) - leading_zeros(count - 1)
    upper = Int128(exponent(pressure_sum)) + 1 + count_exponent
    for spacing in dx
        upper += Int128(exponent(spacing)) + 1
    end
    return upper - Int128(exponent(prevfloat(γ - one(T))))
end

function _stored_pressure_energy_rational(pe, gamma, dx)
    total = zero(Rational{BigInt})
    for pressure in pe
        total += _exact_rational(pressure)
    end
    return total * prod(_exact_rational, dx) / (_exact_rational(gamma) - 1)
end

# Pressure and gamma have been validated by the public diagnostic. Preserve
# ordinary summation/order; recover the complete integral on intermediate range
# loss or when the positive upper bound cannot exclude final overflow.
function _stored_pressure_internal_energy(
    pe::AbstractArray{T},
    γ::T,
    dx::NTuple{D,T},
    state::Val{State} = Val(false),
) where {D,T,State}
    pressure_sum = sum(pe)
    denominator = γ - one(T)
    unscaled = pressure_sum / denominator
    volume = prod(dx)
    result = unscaled * volume
    lost =
        !isfinite(pressure_sum) ||
        _spectral_quotient_lost_range(pressure_sum, denominator, unscaled) ||
        _spectral_product_lost_range(unscaled, volume, result)
    # Contiguous products cover either multiplication association in D <= 3.
    for first = 1:length(dx)
        partial = one(T)
        for last = first:length(dx)
            product = partial * dx[last]
            lost |= _spectral_product_lost_range(partial, dx[last], product)
            partial = product
        end
    end
    if !lost && !iszero(pressure_sum)
        upper = _pressure_energy_upper_exponent(pressure_sum, γ, dx, length(pe))
        lost = upper > exponent(floatmax(T))
    end
    if lost
        return _energy_rounded(_from_exact(T, _stored_pressure_energy_rational(pe, γ, dx)), state)
    end
    State || return result
    iszero(pressure_sum) && return _energy_zero(result, state)
    lower, upper = _energy_positive_interval(result, Int128(length(pe)) + D + 4, precision(T))
    return _energy_result(result, lower, upper, state)
end

"""
    electron_internal_energy(n, closure, g; pe=nothing) -> Real
    electron_internal_energy(n, B, closure, g; pe=nothing) -> Real

Electron closure energy integrated over the grid:

  - evolving scalar pressure: `∫ pe/(γ−1) dV`, requiring the stored state through
    `pe=stepper.fields.pe`; density alone cannot reconstruct this reservoir;
  - polytropic `γ ≠ 1`: `∫ p_e/(γ−1) dV` from the algebraic closure;
  - `γ = 1` (isothermal): electron free energy `T_e ∫ n ln n dV`, with cells
    at `n ≤ 0` contributing zero;
  - CGL (gyrotropic): `∫ (p_⊥ + p_∥/2) dV`, requiring the B-taking method.
    The density-only method retains its existing `NaN` result for CGL.

For finite Float32/64 isothermal data and temperature, states whose positive
densities are all within `1/256` of one use bounded complete free-energy
evaluation. Other finite states use a compensated Float64 reduction. Unresolved
bounds or range-sensitive operations use the complete stored-input expression
before final rounding. The compensated path does not guarantee single rounding.
Nonpositive densities retain their existing zero contribution.

For finite Float32/64 algebraic polytropic inputs, branch selection retains the
stored closure gamma, including when closure and grid precisions differ.
Ordinary `gamma != 1` states use compensated accumulation; range-sensitive
cases retain the complete density ratio, power, coefficient and cell spacings
before final rounding. This ordinary path does not guarantee single rounding.
Exact stored `gamma == 1` uses the complete logarithmic expression with the
coefficient `pe0/n0`, without rounding that ratio first.

For finite Float32/64 CGL inputs and invariant coefficients, range-sensitive
cases retain the stored density, field components, coefficients and individual
cell spacings through the complete integral before final rounding. Inputs
certified free of range loss retain the existing floating arithmetic. At zero
field with nonzero parallel pressure, the existing singular `Inf`/`NaN` result
is preserved. This diagnostic uses the supplied field magnitude, without the
floor used by the pressure-force calculation.

Algebraic closures reject an alternate `pe` argument. This function integrates
supplied state without evolving it. See [`energy_budget`](@ref) for continuum
model qualifications and particle/field time levels; this diagnostic does not
imply exact discrete energy conservation.
"""
function electron_internal_energy(
    n::Array{T,D},
    closure::ElectronClosure,
    g::FourierGrid{D,T};
    pe = nothing,
) where {D,T}
    return _electron_internal_energy_checked(n, closure, g, pe, Val(false))
end

function _electron_internal_energy_checked(
    n::Array{T,D},
    closure::ElectronClosure,
    g::FourierGrid{D,T},
    pe,
    state::Val,
) where {D,T}
    _require_grid_array(:n, n, g)
    closure isa EvolvingCGLElectrons &&
        throw(ArgumentError("use gyrotropic_electron_diagnostics with the two stored pressures"))
    if _evolves_pressure(closure)
        pe === nothing && throw(
            ArgumentError(
                "$(nameof(typeof(closure))) energy requires explicit stored pressure via pe=",
            ),
        )
        pe isa AbstractArray{T,D} ||
            throw(ArgumentError("stored pressure must match grid precision and dimension"))
        _validate_evolving_pressure(pe, g)
        γ = _require_finite_real("γ", closure.γ, T)
        γ > one(T) ||
            throw(ArgumentError("evolving electron γ must be greater than one at grid precision"))
        return _energy_pressure_result(
            _stored_pressure_internal_energy(pe, γ, g.dx, state),
            γ,
            state,
        )
    end
    pe === nothing ||
        throw(ArgumentError("algebraic electron energy does not accept an alternate pe"))
    # a gyrotropic (CGL) closure needs |B| for its internal energy — use the
    # (n, B, closure, g) method; degrade to NaN here rather than throwing downstream.
    is_anisotropic(closure) && return _energy_unknown(T(NaN), state)
    if T <: Union{Float32,Float64} && closure isa IsothermalElectrons{<:Union{Float32,Float64}}
        return _isothermal_energy(n, closure.Te, g.dx, state)
    end
    if T <: Union{Float32,Float64} && closure isa PolytropicElectrons{<:Union{Float32,Float64}}
        if all(isfinite, (closure.pe0, closure.n0, closure.γ)) &&
           closure.pe0 >= 0 &&
           closure.n0 > 0 &&
           closure.γ > 0 &&
           all(isfinite, n) &&
           all(isfinite, g.dx)
            return _polytropic_energy(n, closure, g.dx, state)
        end
    end
    γ = T(closure_gamma(closure))
    pe = similar(n)
    electron_pressure!(pe, n, closure)
    if γ == one(T)
        # isothermal free energy F_e = T_e ∫ n ln n dV = ∫ p_e ln n dV (p_e = T_e n)
        s = zero(T)
        @inbounds for I in eachindex(pe, n)
            n[I] > zero(T) && (s += pe[I] * log(n[I]))
        end
        return _energy_unknown(s * prod(g.dx), state)
    end
    return _energy_unknown(sum(pe) / (γ - one(T)) * prod(g.dx), state)
end

# scalar closures do not need B — accept it for interface symmetry with the CGL method
function electron_internal_energy(
    n::Array{T,D},
    B::NTuple{3,<:Array{T,D}},
    closure::ElectronClosure,
    g::FourierGrid{D,T};
    pe = nothing,
) where {D,T}
    _require_grid_tuple(:B, B, g)
    return electron_internal_energy(n, closure, g; pe)
end

# The ordinary CGL reduction and its error certificate share one traversal.
@inline function _cgl_energy_normal_product(a, b, product::T) where {T}
    return isfinite(product) && (iszero(a) || iszero(b) || abs(product) >= T(2) * floatmin(T))
end
@inline function _cgl_energy_normal_conversion(a, converted::T) where {T}
    return isfinite(converted) && (iszero(a) || abs(converted) >= T(2) * floatmin(T))
end
@inline function _cgl_energy_normal_quotient(a, b, quotient::T) where {T}
    return isfinite(b) &&
           !iszero(b) &&
           isfinite(quotient) &&
           (iszero(a) || abs(quotient) >= T(2) * floatmin(T))
end

function _cgl_energy_probe(n::Array{T,D}, B, closure, dx, ::Val{check}) where {T,D,check}
    s = zero(T)
    absolute = largest = zero(T)
    normal = true
    active = false
    nonnegative = !check || (closure.Cperp >= 0 && closure.Cpar >= 0)
    @inbounds for I in eachindex(n, B[1], B[2], B[3])
        bx, by, bz = B[1][I], B[2][I], B[3][I]
        x2, y2, z2 = bx^2, by^2, bz^2
        norm2 = x2 + y2 + z2
        Bmag = sqrt(norm2)
        perpendicular = T(cgl_pperp(closure, n[I], Bmag))
        parallel = T(cgl_ppar(closure, n[I], Bmag))
        half_parallel = T(0.5) * parallel
        s += perpendicular + half_parallel
        if check
            absolute += abs(perpendicular) + abs(half_parallel)
            largest = max(largest, abs(perpendicular), abs(half_parallel))
            nonnegative &= n[I] >= zero(T)
            zero_cell =
                iszero(n[I]) ||
                (iszero(closure.Cperp) && iszero(closure.Cpar)) ||
                (iszero(bx) && iszero(by) && iszero(bz) && iszero(closure.Cpar))
            zero_cell && continue
            active = true
            C = typeof(closure.Cperp)
            density, field = C(n[I]), C(Bmag)
            normal &=
                _cgl_energy_normal_product(bx, bx, x2) &&
                _cgl_energy_normal_product(by, by, y2) &&
                _cgl_energy_normal_product(bz, bz, z2) &&
                isfinite(norm2) &&
                _cgl_energy_normal_conversion(n[I], density) &&
                _cgl_energy_normal_conversion(Bmag, field)
            if !iszero(closure.Cperp)
                perp_product = closure.Cperp * density
                raw_perpendicular = perp_product * field
                normal &=
                    _cgl_energy_normal_product(closure.Cperp, density, perp_product) &&
                    _cgl_energy_normal_product(perp_product, field, raw_perpendicular) &&
                    _cgl_energy_normal_conversion(raw_perpendicular, perpendicular)
            end
            if !iszero(closure.Cpar)
                par_product = closure.Cpar * density
                par_square = par_product * density
                par_cube = par_square * density
                denominator = field * field
                raw_parallel = par_cube / denominator
                normal &=
                    _cgl_energy_normal_product(closure.Cpar, density, par_product) &&
                    _cgl_energy_normal_product(par_product, density, par_square) &&
                    _cgl_energy_normal_product(par_square, density, par_cube) &&
                    _cgl_energy_normal_product(field, field, denominator) &&
                    _cgl_energy_normal_quotient(par_cube, denominator, raw_parallel) &&
                    _cgl_energy_normal_conversion(raw_parallel, parallel) &&
                    _cgl_energy_normal_product(T(0.5), parallel, half_parallel)
            end
        end
    end
    volume = prod(dx)
    result = s * volume
    if check
        unscaled_absolute = absolute
        absolute *= abs(volume)
        normal &=
            isfinite(s) &&
            isfinite(unscaled_absolute) &&
            _cgl_energy_normal_product(s, volume, result) &&
            _cgl_energy_normal_product(unscaled_absolute, abs(volume), absolute)
        for first in eachindex(dx)
            partial = one(T)
            for last = first:length(dx)
                product = partial * dx[last]
                normal &= _cgl_energy_normal_product(partial, dx[last], product)
                partial = product
            end
        end
    end
    return result, absolute, normal, active, largest, nonnegative
end

# Normal operations bound each component's exact/rounded ratio in both
# directions by 2^19. At most two nonnegative components contribute per cell.
# Individual spacing exponents retain the complete volume in both bounds.
function _cgl_energy_positive_certified(largest::T, dx, count::Int) where {T}
    (count > 0 && isfinite(largest) && largest > zero(T)) || return false
    count_exponent = 128 - leading_zeros(Int128(count) - 1)
    lower = Int128(exponent(largest)) - 19
    upper = Int128(exponent(largest)) + 21 + count_exponent
    for spacing in dx
        (isfinite(spacing) && !iszero(spacing)) || return false
        e = Int128(exponent(abs(spacing)))
        lower += e
        upper += e + 1
    end
    return lower >= exponent(floatmin(T)) && upper <= exponent(floatmax(T))
end

function _cgl_energy_normal_certified(value::T, absolute::T, count::Int, ::Type{C}) where {T,C}
    p = min(precision(T), precision(C))
    k = Int128(count) + 22
    k <= Int128(1) << (p - 2) || return false
    # A parallel term has at most 19 normal rounding factors, including
    # closure/grid conversions and the squared norm's inverse factors. Add
    # one cell addition, count-1 grid additions, and <=3 volume products.
    # The positive absolute evaluation has the same bound. Signed subnormal
    # additions are exact on the field-precision lattice.
    delta = ldexp(T(k), -p)
    factor = nextfloat(delta / (one(T) - T(2) * delta))
    error = nextfloat(factor * absolute)
    return prevfloat(abs(value) - error) >= floatmin(T) && isfinite(nextfloat(abs(value) + error))
end

function _cgl_energy_exact(
    n::Array{T,D},
    B,
    closure,
    dx,
    ordinary,
    offset::Rational{BigInt} = zero(Rational{BigInt}),
) where {T,D}
    Q = Rational{BigInt}
    perpendicular, parallel = _exact_rational(closure.Cperp), _exact_rational(closure.Cpar)
    volume = prod(_exact_rational, dx)
    rational = offset
    radicands, coefficients = Q[], Q[]
    indices = Dict{Q,Int}()
    for I in eachindex(n, B[1], B[2], B[3])
        density = _exact_rational(n[I])
        iszero(density) && continue
        norm2 = sum(_exact_rational(component[I])^2 for component in B)
        if iszero(norm2)
            # The existing CGL law is singular for nonzero parallel pressure
            # at zero field; preserve its visible Inf/NaN rather than invent a floor.
            iszero(parallel) || return ordinary
            continue
        end
        rational += parallel * density^3 * volume / (2norm2)
        a = perpendicular * density * volume
        iszero(a) && continue
        index = get(indices, norm2, 0)
        if index != 0
            coefficients[index] += a
        else
            root = _relativistic_rational_sqrt(norm2)
            if root === nothing
                push!(radicands, norm2)
                push!(coefficients, a)
                indices[norm2] = length(radicands)
            else
                rational += a * root
            end
        end
    end
    return _finish_relativistic_energy(T, rational, radicands, coefficients)
end

function _cgl_energy_checked(
    n::Array{T,D},
    B,
    closure::CGLElectrons{C},
    dx,
    state::Val{State} = Val(false),
) where {T,D,C,State}
    value, absolute, normal, active, largest, nonnegative =
        _cgl_energy_probe(n, B, closure, dx, Val(true))
    !active && iszero(value) && return _energy_zero(value, state)
    if normal
        positive_certified =
            nonnegative && !iszero(value) && _cgl_energy_positive_certified(largest, dx, length(n))
        if positive_certified || _cgl_energy_normal_certified(value, absolute, length(n), C)
            State || return value
            count = Int128(length(n)) + 22
            lower, upper =
                nonnegative ?
                _energy_positive_interval(value, count, min(precision(T), precision(C))) :
                _energy_reduction_interval(value, absolute, count, min(precision(T), precision(C)))
            return _energy_result(value, lower, upper, state)
        end
    end
    finite =
        isfinite(closure.Cperp) &&
        isfinite(closure.Cpar) &&
        all(isfinite, n) &&
        all(isfinite, dx) &&
        all(a -> all(isfinite, a), B)
    return finite === true ? _energy_rounded(_cgl_energy_exact(n, B, closure, dx, value), state) :
           _energy_unknown(value, state)
end

function electron_internal_energy(
    n::Array{T,D},
    B::NTuple{3,<:Array{T,D}},
    closure::CGLElectrons,
    g::FourierGrid{D,T};
    pe = nothing,
) where {D,T}
    pe === nothing ||
        throw(ArgumentError("algebraic electron energy does not accept an alternate pe"))
    _require_grid_array(:n, n, g)
    _require_grid_tuple(:B, B, g)
    # gyrotropic internal energy ½ tr(P_e) = p_⊥ + p_∥/2 with the CGL-slaved
    # pressures p_⊥ = C_⊥ n|B|, p_∥ = C_∥ n³/|B|² (cgl_pperp / cgl_ppar).
    if T <: Union{Float32,Float64} && closure isa CGLElectrons{<:Union{Float32,Float64}}
        return _cgl_energy_checked(n, B, closure, g.dx)
    end
    return first(_cgl_energy_probe(n, B, closure, g.dx, Val(false)))
end

"""
    mode_amplitude(field, g, m::NTuple{D,Int})

Complex Fourier amplitude Σ_g field_g · exp(−i k·x_g) of integer mode `m`
(k_d = 2π m_d / L_d), for tracking a single wave mode over time.
"""
function mode_amplitude(field::Array{T,D}, g::FourierGrid{D,T}, m::NTuple{D,Int}) where {D,T}
    _require_grid_array(:field, field, g)
    acc = zero(Complex{T})
    kk = ntuple(d -> T(2π) * m[d] / g.L[d], D)
    @inbounds for I in CartesianIndices(field)
        t = Tuple(I)
        phase = zero(T)
        for d = 1:D
            phase += kk[d] * (t[d] - 1) * g.dx[d]
        end
        acc += field[I] * cis(-phase)
    end
    return acc
end
