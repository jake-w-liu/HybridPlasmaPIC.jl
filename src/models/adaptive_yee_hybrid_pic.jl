const _AYHYMControls = @NamedTuple{
    edge_atol::_CompositeQ,
    face_atol::_CompositeQ,
    position_atol::_CompositeQ,
    velocity_atol::_CompositeQ,
    max_iterations::Int,
    max_orbit_iterations::Int,
}

const _AYHYMPath =
    @NamedTuple{start::_AdaptiveYeePoint, finish::_AdaptiveYeePoint, charge::_CompositeQ}

const _AYHYMCurrent = @NamedTuple{
    charge_before::Vector{_CompositeQ},
    charge_after::Vector{_CompositeQ},
    impulse::Vector{_CompositeQ},
}

const _AYHYMPrevious{T} =
    @NamedTuple{magnetic::Vector{_CompositeQ}, ions::Vector{_AdaptiveYeeHybridIon{T}}}

const _AYHYMDensity =
    @NamedTuple{ion_charge_density::Vector{_CompositeQ}, live_leaf_charge::Vector{_CompositeQ}}

const _AYHYMOhmic = @NamedTuple{electric::Vector{_CompositeQ}, joule_work::_CompositeQ}
const _AYHYMElectronHeat = NamedTuple{
    (:energy, :deposited, :previous),
    <:Tuple{Vector{_CompositeQ},Vector{_CompositeQ},Union{Nothing,Vector{_CompositeQ}}},
}

const _AYHYMReceipt{T} = @NamedTuple{
    dt::T,
    iterations::Int,
    coupled_evaluations::Int,
    edge_tolerance::_CompositeQ,
    face_tolerance::_CompositeQ,
    position_tolerance::_CompositeQ,
    velocity_tolerance::_CompositeQ,
    max_edge_residual::_CompositeQ,
    max_face_residual::_CompositeQ,
    magnetic_energy_before::_CompositeQ,
    magnetic_energy_after::_CompositeQ,
    magnetic_energy_change::_CompositeQ,
    magnetic_applied_work::_CompositeQ,
    kinetic_before::_CompositeQ,
    kinetic_after::_CompositeQ,
    kinetic_change::_CompositeQ,
    ion_electric_work::_CompositeQ,
    velocity_residual_work::_CompositeQ,
    drift_residual_work::_CompositeQ,
    ideal_ion_work::_CompositeQ,
    face_residual_work::_CompositeQ,
    edge_residual_work::_CompositeQ,
    total_energy_change::_CompositeQ,
}

struct _AdaptiveYeeHybridPhase{T}
    time::T
    step::Int
    magnetic::Vector{_CompositeQ}
    electric::Vector{T}
    ions::Vector{_AdaptiveYeeHybridIon{T}}
    paths::Vector{_AYHYMPath}
    current::_AYHYMCurrent
    receipt::Union{Nothing,_AYHYMReceipt{T}}
    previous::Union{Nothing,_AYHYMPrevious{T}}
    density::Union{Nothing,_AYHYMDensity}
    ohmic::Union{Nothing,_AYHYMOhmic}
    electron_heat::Union{Nothing,_AYHYMElectronHeat}

    function _AdaptiveYeeHybridPhase{T}(
        time::T,
        step::Int,
        magnetic::Vector{_CompositeQ},
        electric::Vector{T},
        ions::Vector{_AdaptiveYeeHybridIon{T}},
        paths::Vector{_AYHYMPath},
        current::_AYHYMCurrent,
        receipt::Union{Nothing,_AYHYMReceipt{T}},
        previous::Union{Nothing,_AYHYMPrevious{T}},
        density::Union{Nothing,_AYHYMDensity},
        ohmic::Union{Nothing,_AYHYMOhmic},
        electron_heat::Union{Nothing,_AYHYMElectronHeat},
    ) where {T}
        return new{T}(
            time,
            step,
            magnetic,
            electric,
            ions,
            paths,
            current,
            receipt,
            previous,
            density,
            ohmic,
            electron_heat,
        )
    end
end

struct _AYHYMRegridReport{T}
    time::T
    step::Int
    before_refinements::Tuple
    after_refinements::Tuple
    magnetic_energy_before::_CompositeQ
    magnetic_energy_after::_CompositeQ
    mesh_work::_CompositeQ
end

struct _AYHYMPendingRegrid{T}
    origin::NamedTuple
    meshes::Vector{Tuple}
    last::_AYHYMRegridReport{T}
    mesh_work::_CompositeQ

    function _AYHYMPendingRegrid(
        origin::NamedTuple,
        meshes::Vector{Tuple},
        last::_AYHYMRegridReport{T},
        mesh_work::_CompositeQ,
    ) where {T}
        return new{T}(origin, meshes, last, mesh_work)
    end
end

struct _AdaptiveYeeHybridContext{T<:Union{Float32,Float64},N,C<:AdaptiveYeeCoupling{T}}
    operator::AdaptiveYeeHallInduction{T}
    coupling::C
    density::N
    phase::_AdaptiveYeeHybridPhase{T}
    remesh::Union{Nothing,_AYHYMPendingRegrid{T}}
end

"""
    AdaptiveYeeHybridPIC(mesh, magnetic, ions, ion_charge_density;
                         dt, edge_atol, face_atol, position_atol, velocity_atol,
                         max_iterations, max_orbit_iterations, resistivity=nothing,
                         electron_heat=nothing)

Own a synchronized adaptive Yee Hall and mobile-ion phase on a fully
periodic domain. Supply a fixed charge density or an
[`AdaptiveYeePathIonDensity`](@ref) policy. An optional nonnegative
resistivity adds electron-ion friction and magnetic Joule loss. Advance
via `step!(model)` at the represented interval `dt`. Read a detached
accepted state with `adaptive_yee_hybrid_state(model)`.
Supply `electron_heat` as a nonnegative initial energy density to
accumulate resistive heat as exact per-leaf energy. A scalar supplies a
uniform density, and a vector follows the canonical leaf order.
"""
struct AdaptiveYeeHybridPIC{T<:Union{Float32,Float64},N}
    _controls::_AYHYMControls
    dt::T
    _state::Base.RefValue{_AdaptiveYeeHybridContext{T,N}}
    _busy::Threads.Atomic{Bool}
end

function _ayhym_duration(::Type{T}, dt::_AycScalar) where {T}
    isfinite(dt) && dt >= 0 ||
        throw(ArgumentError("adaptive Yee hybrid model requires finite nonnegative dt"))
    iszero(dt) && return zero(T)
    stored = dt isa T ? dt : _from_exact(T, _exact_rational(dt))
    isfinite(stored) && stored > 0 ||
        throw(ArgumentError("adaptive Yee hybrid model dt is outside represented range"))
    return stored
end

_ayhym_density(profile, count) = _amv_leaf_values(profile, count, "ion charge density")

function _ayhym_density(policy::AdaptiveYeePathIonDensity, count)
    return AdaptiveYeePathIonDensity(_ayhy_path_background(policy.background, count))
end

function _ayhym_stationary_heat(energy::Vector{_CompositeQ})
    return (; energy, deposited = fill(zero(_CompositeQ), length(energy)), previous = nothing)
end

_ayhym_initial_heat(operator, ::Nothing) = nothing
function _ayhym_initial_heat(operator, profile)
    operator._resistivity === nothing &&
        throw(ArgumentError("adaptive Yee hybrid electron heating requires resistivity"))
    volumes = operator.topology.cell_volumes
    density = _amv_leaf_values(profile, length(volumes), "electron heat density")
    all(>=(zero(_CompositeQ)), density) ||
        throw(ArgumentError("adaptive Yee hybrid electron heat density must be nonnegative"))
    return _ayhym_stationary_heat(map(*, density, volumes))
end

function _ayhym_deposit_heat(energy::Vector{_CompositeQ}, solved)
    deposited = get(solved, :leaf_joule_work, nothing)
    deposited isa Vector{_CompositeQ} && length(deposited) == length(energy) ||
        throw(ArgumentError("adaptive Yee hybrid accepted step lacks its leaf Joule work"))
    return (; energy = energy + deposited, deposited, previous = energy)
end

function _ayhym_phase(time::T, step::Int, solved, previous, electron_heat = nothing) where {T}
    paths = Vector{_AYHYMPath}(undef, length(solved.orbits))
    for (i, orbit) in enumerate(solved.orbits)
        paths[i] = (;
            start = orbit.trajectory.start,
            finish = orbit.trajectory.finish,
            charge = orbit.trajectory.charge,
        )
    end
    deposited = solved.current
    current = (; deposited.charge_before, deposited.charge_after, deposited.impulse)
    charge_density = get(solved, :ion_charge_density, nothing)
    density = if charge_density === nothing
        nothing
    else
        live_charge = get(solved, :live_leaf_charge, nothing)
        charge_density isa Vector{_CompositeQ} && live_charge isa Vector{_CompositeQ} || throw(
            ArgumentError("adaptive Yee hybrid solution has invalid path density storage"),
        )
        (ion_charge_density = charge_density, live_leaf_charge = live_charge)
    end
    return _AdaptiveYeeHybridPhase{T}(
        time,
        step,
        solved.magnetic,
        solved.electric,
        solved.ions,
        paths,
        current,
        iszero(solved.receipt.dt) ? nothing : solved.receipt,
        previous,
        density,
        get(solved, :ohmic, nothing),
        electron_heat,
    )
end

function AdaptiveYeeHybridPIC(
    mesh::CartesianAMRHierarchy{3,T},
    magnetic::AbstractVector,
    ions::AbstractVector,
    ion_charge_density;
    dt::_AycScalar,
    edge_atol::_AycScalar,
    face_atol::_AycScalar,
    position_atol::_AycScalar,
    velocity_atol::_AycScalar,
    max_iterations::Integer,
    max_orbit_iterations::Integer,
    resistivity = nothing,
    electron_heat = nothing,
) where {T}
    _amv_mode(T)
    all(mesh.periodic_axes) ||
        throw(ArgumentError("adaptive Yee hybrid model requires all axes to be periodic"))
    stored_dt = _ayhym_duration(T, dt)
    stored_dt > 0 || throw(ArgumentError("adaptive Yee hybrid model requires positive fixed dt"))
    coupling = AdaptiveYeeCoupling(mesh)
    operator = AdaptiveYeeHallInduction{T}(coupling; resistivity)
    heat = _ayhym_initial_heat(operator, electron_heat)
    density = _ayhym_density(ion_charge_density, length(operator.topology.addresses))
    initial = adaptive_yee_hybrid_step(
        operator,
        coupling,
        magnetic,
        ions,
        density,
        zero(T);
        edge_atol,
        face_atol,
        position_atol,
        velocity_atol,
        max_iterations,
        max_orbit_iterations,
    )
    controls = (;
        edge_atol = _exact_rational(edge_atol),
        face_atol = _exact_rational(face_atol),
        position_atol = _exact_rational(position_atol),
        velocity_atol = _exact_rational(velocity_atol),
        max_iterations = Int(max_iterations),
        max_orbit_iterations = Int(max_orbit_iterations),
    )
    phase = _ayhym_phase(zero(T), 0, initial, nothing, heat)
    context = _AdaptiveYeeHybridContext(operator, coupling, density, phase, nothing)
    return AdaptiveYeeHybridPIC{T,typeof(density)}(
        controls,
        stored_dt,
        Ref{_AdaptiveYeeHybridContext{T,typeof(density)}}(context),
        Threads.Atomic{Bool}(false),
    )
end

function _ayhym_acquire(model)
    Threads.atomic_cas!(model._busy, false, true) == false ||
        throw(ArgumentError("adaptive Yee hybrid model already has an active operation"))
    return nothing
end

_ayhym_release(model) = (Threads.atomic_xchg!(model._busy, false); nothing)

function _ayhym_solve(operator, coupling, density, controls, magnetic, ions, dt; heating = false)
    return adaptive_yee_hybrid_step(
        operator, coupling, magnetic, ions, density, dt; controls..., leaf_joule_work = heating,
    )
end

function _ayhym_advance(context::_AdaptiveYeeHybridContext, controls, stored_dt)
    old = context.phase
    next_time, next_step = _validated_step_clock(old.time, old.step, stored_dt)
    next_time > old.time || throw(ArgumentError("adaptive Yee hybrid model clock must advance"))
    operator, coupling, density = context.operator, context.coupling, context.density
    heat = old.electron_heat
    solved = _ayhym_solve(
        operator, coupling, density, controls, old.magnetic, old.ions, stored_dt;
        heating = heat !== nothing,
    )
    solved.current.charge_before == old.current.charge_after ||
        throw(ArgumentError("adaptive Yee hybrid step does not start at its accepted charge"))
    previous = (; old.magnetic, old.ions)
    candidate_heat = heat === nothing ? nothing : _ayhym_deposit_heat(heat.energy, solved)
    candidate = _ayhym_phase(next_time, next_step, solved, previous, candidate_heat)
    return _AdaptiveYeeHybridContext(operator, coupling, density, candidate, nothing)
end

function step!(model::AdaptiveYeeHybridPIC{T}, dt::_AycScalar = model.dt) where {T}
    _ayhym_acquire(model)
    try
        _amv_mode(T)
        stored_dt = _ayhym_duration(T, dt)
        iszero(stored_dt) && return model
        isequal(stored_dt, model.dt) ||
            throw(ArgumentError("adaptive Yee hybrid model requires its configured fixed dt"))
        candidate = _ayhym_advance(model._state[], model._controls, stored_dt)
        model._state[] = candidate
        return model
    finally
        _ayhym_release(model)
    end
end

function _ayhym_phase_data(s)
    state = (; s.time, s.step, s.magnetic, s.electric, s.ions, s.paths, s.current, s.receipt)
    density = s.density
    density === nothing || (state = (; state..., density...))
    s.ohmic === nothing || (state = (; state..., s.ohmic))
    return s.electron_heat === nothing ? state : (; state..., s.electron_heat)
end

"""Return a detached snapshot of the accepted fields, ions, charge and signed work."""
function adaptive_yee_hybrid_state(model::AdaptiveYeeHybridPIC)
    _ayhym_acquire(model)
    try
        context = model._state[]
        state = (; model.dt, _ayhym_phase_data(context.phase)...)
        remesh = context.remesh
        remesh === nothing && return deepcopy(state)
        pending = (;
            state...,
            remesh.mesh_work,
            last_regrid = _ayhym_regrid_report(remesh.last),
            last_physical_receipt = remesh.origin.phase.receipt,
            physical_refinements = remesh.origin.configuration.refinements,
        )
        ohmic = get(remesh.origin.phase, :ohmic, nothing)
        ohmic === nothing || (pending = (; pending..., last_physical_ohmic = ohmic))
        heat = get(remesh.origin.phase, :electron_heat, nothing)
        return deepcopy(heat === nothing ? pending : (; pending..., last_physical_electron_heat = heat))
    finally
        _ayhym_release(model)
    end
end

include("adaptive_yee_hybrid_regrid.jl")
