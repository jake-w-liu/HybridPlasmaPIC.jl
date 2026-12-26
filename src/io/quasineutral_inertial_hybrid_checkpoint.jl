const _QNI_CHECKPOINT_FIELDS = (
    :integrator,
    :schema_version,
    :integrator_policy,
    :config,
    :time,
    :step,
    :last_dt,
    :particles,
    :magnetic,
    :internal_energy,
    :initial_energy,
    :energy,
    :last_energy_change,
)

# Keep the original schemas 1 and 2 for models without heat conduction.
const _QNI_FRICTION_CHECKPOINT_FIELDS =
    (_QNI_CHECKPOINT_FIELDS..., :last_joule_heating, :cumulative_joule_heating)
const _QNI_POLICY = :periodic_cic_differentiated_current_rk4_v1
const _QNI_FRICTION_POLICY = :periodic_cic_differentiated_current_friction_rk4_v1
const _QNI_HEAT_POLICY = :periodic_cic_differentiated_current_fourier_rk4_v1
const _QNI_FRICTION_HEAT_POLICY = :periodic_cic_differentiated_current_friction_fourier_rk4_v1
const _QNI_TENSOR_DRAG_CHECKPOINT_FIELDS = (_QNI_FRICTION_CHECKPOINT_FIELDS..., :tensor_drag)
const _QNI_TENSOR_DRAG_POLICY = :periodic_cic_differentiated_current_tensor_drag_rk4_v1
const _QNI_TENSOR_DRAG_HEAT_POLICY = :periodic_cic_differentiated_current_tensor_drag_fourier_rk4_v1

function _qni_cic_checkpoint_schema(model)
    if _qni_variable_heat(model)
        # Three variants per law, in order of no friction, scalar friction
        # and tensor drag. Reuse the drag opening when one is already stored.
        tensor = _qni_tensor_drag(model)
        friction = _qni_frictional(model)
        aligned = model.electron_conductivity isa NamedTuple
        limited = model.electron_heat_flux_limit !== nothing
        base, policy = if aligned && limited
            (13, :periodic_cic_inertia_aligned_saturated_rk4_v1)
        elseif limited
            (10, :periodic_cic_inertia_saturated_rk4_v1)
        else
            (7, :periodic_cic_inertia_aligned_rk4_v1)
        end
        if tensor
            return (_QNI_TENSOR_DRAG_CHECKPOINT_FIELDS..., :conduction), base + 2, policy
        end
        keys = friction ? _QNI_FRICTION_CHECKPOINT_FIELDS : _QNI_CHECKPOINT_FIELDS
        return (keys..., :conduction, :heat_opening), base + Int(friction), policy
    end
    if _qni_tensor_drag(model)
        return _qni_conducting(model) ?
               (
            (_QNI_TENSOR_DRAG_CHECKPOINT_FIELDS..., :conduction),
            6,
            _QNI_TENSOR_DRAG_HEAT_POLICY,
        ) : (_QNI_TENSOR_DRAG_CHECKPOINT_FIELDS, 5, _QNI_TENSOR_DRAG_POLICY)
    end
    if _qni_frictional(model)
        return _qni_conducting(model) ?
               ((_QNI_FRICTION_CHECKPOINT_FIELDS..., :conduction), 4, _QNI_FRICTION_HEAT_POLICY) :
               (_QNI_FRICTION_CHECKPOINT_FIELDS, 2, _QNI_FRICTION_POLICY)
    end
    return _qni_conducting(model) ?
           ((_QNI_CHECKPOINT_FIELDS..., :conduction), 3, _QNI_HEAT_POLICY) :
           (_QNI_CHECKPOINT_FIELDS, 1, _QNI_POLICY)
end

function _qni_checkpoint_schema(model)
    fields, schema, policy = _qni_cic_checkpoint_schema(model)
    model.shape isa CIC && return fields, schema, policy
    model.shape isa TSC && return fields, schema + 15, :periodic_tsc_differentiated_current_rk4_v1
    return fields, schema + 30, :periodic_pcs_differentiated_current_rk4_v1
end

_qni_legacy_checkpoint_config(model) = (
    T = typeof(model.electron_mass),
    cells = model.g.n,
    lengths = model.g.L,
    electron_mass = model.electron_mass,
    guide_field = model.guide_field,
    nfloor = model.nfloor,
    adiabatic_index = model.adiabatic_index,
    species = model._species_binding,
)

function _qni_checkpoint_config(model)
    config = _qni_legacy_checkpoint_config(model)
    model.shape isa CIC || (config = merge(config, (shape = model.shape,)))
    if _qni_frictional(model)
        config = merge(config, (collision_rates = model.collision_rates,))
    end
    _qni_conducting(model) || return config
    config = merge(config, (electron_conductivity = model.electron_conductivity,))
    alpha = model.electron_heat_flux_limit
    return alpha === nothing ? config : merge(config, (electron_heat_flux_limit = alpha,))
end

function _qni_checkpoint_locked(model)
    state = _qni_state(model)
    _, schema, policy = _qni_checkpoint_schema(model)
    saved = (
        integrator = :quasineutral_inertial_hybrid,
        schema_version = schema,
        integrator_policy = policy,
        config = _qni_checkpoint_config(model),
        time = state.time,
        step = state.step,
        last_dt = state.last_dt,
        particles = map(_checkpoint_particle_state, state.particles),
        magnetic = state.magnetic,
        internal_energy = state.internal_energy,
        initial_energy = state.initial_energy,
        energy = state.energy,
        last_energy_change = state.last_energy_change,
    )
    if _qni_frictional(model)
        saved = merge(
            saved,
            (
                last_joule_heating = state.last_joule_heating,
                cumulative_joule_heating = state.cumulative_joule_heating,
            ),
        )
    end
    _qni_tensor_drag(model) && (saved = merge(saved, (tensor_drag = state.tensor_drag,)))
    _qni_conducting(model) && (saved = merge(saved, (conduction = state.conduction,)))
    _qni_heat_witness(model) && (saved = merge(saved, (heat_opening = state.heat_opening,)))
    return deepcopy(saved)
end

function _checkpoint_state(model::QuasineutralInertialHybrid)
    _cold_acquire(model)
    try
        return _qni_checkpoint_locked(model)
    finally
        _cold_release(model)
    end
end

function _qni_validate_checkpoint(saved, model::QuasineutralInertialHybrid{T}) where {T}
    _cold_arithmetic(T)
    fields, schema, policy = _qni_checkpoint_schema(model)
    _validate_checkpoint_container(saved, fields)
    keys(saved) == fields &&
        saved.integrator === :quasineutral_inertial_hybrid &&
        saved.schema_version === schema &&
        saved.integrator_policy === policy ||
        throw(ArgumentError("quasineutral checkpoint schema or integrator policy differs"))
    config = _qni_checkpoint_config(model)
    typeof(saved.config) === typeof(config) && isequal(saved.config, config) || throw(
        ArgumentError("quasineutral checkpoint grid, electron parameters or ion binding differs"),
    )
    _validate_checkpoint_clock_state(saved, T)
    saved.last_dt isa T && isfinite(saved.last_dt) || throw(
        ArgumentError("quasineutral checkpoint timestep must be finite and use grid precision"),
    )
    if iszero(saved.step)
        isequal(saved.time, zero(T)) && isequal(saved.last_dt, zero(T)) ||
            throw(ArgumentError("unstepped quasineutral checkpoint must start at time zero"))
    else
        0 < saved.last_dt <= saved.time &&
            (saved.step != 1 || isequal(saved.time, saved.last_dt)) ||
            throw(ArgumentError("quasineutral checkpoint timestep differs from its clock"))
    end

    saved.particles isa Vector && length(saved.particles) == length(model._species_binding) ||
        throw(ArgumentError("quasineutral checkpoint requires its ordered ion populations"))
    species = _ElectrostaticHostParticle{1,T}[
        _checkpoint_species(record, Val(1), T) for record in saved.particles
    ]
    phase = _qni_phase(
        model,
        species,
        saved.magnetic,
        saved.internal_energy,
        (saved.time, saved.step),
        saved.last_dt,
        nothing,
    )
    initial, change = saved.initial_energy, saved.last_energy_change
    initial isa _QuasineutralEnergy &&
        all(x -> isfinite(x) && x >= 0, initial) &&
        change isa _QuasineutralEnergy &&
        all(isfinite, change) &&
        saved.energy isa _QuasineutralEnergy &&
        isequal(saved.energy, phase.energy) || throw(
        ArgumentError("quasineutral checkpoint energy differs from its reconstructed endpoint"),
    )
    preceding = map(-, Tuple(phase.energy), Tuple(change))
    all(>=(zero(_QuasineutralQ)), preceding) ||
        throw(ArgumentError("quasineutral checkpoint implies negative preceding energy"))
    if model.adiabatic_index === nothing
        iszero(initial.internal) && iszero(change.internal) ||
            throw(ArgumentError("pressureless quasineutral checkpoint cannot carry thermal work"))
    end
    # Every admitted state includes the same longitudinal field. The initial
    # and preceding states need not have a saved particle or heat witness.
    guide = _exact_rational(only(model.g.L)) * _exact_rational(model.guide_field)^2 / 2
    for energy in (initial, _QuasineutralEnergy(preceding))
        energy.magnetic >= guide ||
            throw(ArgumentError("quasineutral magnetic energy falls below the guide field energy"))
        if model.adiabatic_index !== nothing && iszero(energy.internal)
            throw(ArgumentError("adiabatic quasineutral history requires positive thermal energy"))
        end
    end
    if iszero(saved.step)
        isequal(initial, phase.energy) && all(iszero, change) ||
            throw(ArgumentError("unstepped quasineutral checkpoint must have zero energy change"))
    elseif saved.step == 1
        preceding == Tuple(initial) ||
            throw(ArgumentError("first quasineutral step must balance against its initial energy"))
    end
    last_joule, cumulative_joule = if _qni_frictional(model)
        _qni_checkpoint_joule(saved.last_joule_heating, saved.cumulative_joule_heating, saved.step)
    else
        (zero(_QuasineutralQ), zero(_QuasineutralQ))
    end
    conduction = if _qni_conducting(model)
        _qni_checkpoint_conduction(saved.conduction, phase, change.internal)
    else
        nothing
    end
    tensor_drag = if _qni_tensor_drag(model)
        _qni_checkpoint_tensor_drag(
            model,
            saved.tensor_drag,
            phase,
            preceding,
            last_joule,
            cumulative_joule,
            conduction,
        )
    else
        nothing
    end
    heat_opening = if _qni_heat_witness(model)
        opening = saved.heat_opening
        if iszero(phase.step)
            opening === nothing ||
                throw(ArgumentError("unstepped quasineutral heat cannot have an opening"))
        else
            _qni_replay_step(model, opening, phase, preceding, last_joule, conduction, nothing)
        end
        opening
    else
        nothing
    end
    return _QuasineutralInertialPhase(
        phase.particles,
        phase.magnetic,
        phase.internal_energy,
        phase.electric,
        phase.density,
        phase.electron_velocity,
        phase.time,
        phase.step,
        phase.last_dt,
        initial,
        phase.energy,
        change,
        last_joule,
        cumulative_joule,
        conduction,
        tensor_drag,
        heat_opening,
    )
end

function _qni_checkpoint_tensor_drag(
    model::QuasineutralInertialHybrid{T},
    history,
    phase,
    preceding,
    last_joule,
    cumulative_joule,
    conduction,
) where {T}
    history isa _QuasineutralDragHistory{T} ||
        throw(ArgumentError("quasineutral tensor drag requires a typed work history"))
    valid(receipt, joule) =
        all(isfinite, (receipt.electron_work, receipt.ion_work, receipt.ion_impulse...)) &&
        receipt.electron_work + receipt.ion_work + joule == 0
    last, cumulative = history.last, history.cumulative
    valid(last, last_joule) && valid(cumulative, cumulative_joule) ||
        throw(ArgumentError("quasineutral tensor drag work does not balance its Joule receipt"))
    opening = history.opening
    if iszero(phase.step)
        z = _qni_zero_drag_receipt()
        opening === nothing && last == z && cumulative == z ||
            throw(ArgumentError("unstepped quasineutral tensor drag must have no work or witness"))
        return history
    end
    if phase.step == 1
        last == cumulative ||
            throw(ArgumentError("first quasineutral step must carry its whole tensor drag receipt"))
    end
    _qni_replay_step(model, opening, phase, preceding, last_joule, conduction, last)
    return history
end

function _qni_replay_step(
    model::QuasineutralInertialHybrid{T},
    opening,
    phase,
    preceding,
    last_joule,
    conduction,
    expected_drag,
) where {T}
    opening isa _QuasineutralDragOpening{T} &&
        length(opening.phase_space) == length(phase.particles) &&
        all(i -> isassigned(opening.phase_space, i), eachindex(opening.phase_space)) ||
        throw(ArgumentError("quasineutral source requires the latest opening phase"))
    opened = map(opening.phase_space, phase.particles) do marker, endpoint
        ParticleSet{1,T}(
            (marker.x,),
            marker.v,
            endpoint.weight,
            endpoint.id,
            endpoint.tag,
            endpoint.q,
            endpoint.m,
        )
    end
    fixed = Tuple(a for ps in phase.particles for a in _yee_fluid_ion_arrays(ps))
    moving = Tuple(a for marker in opening.phase_space for a in (marker.x, marker.v...))
    _yee_check_independent_arrays((
        fixed...,
        moving...,
        opening.magnetic...,
        opening.internal_energy,
        phase.magnetic...,
        phase.internal_energy,
    ))
    old =
        (particles = opened, magnetic = opening.magnetic, internal_energy = opening.internal_energy)
    _qni_validate_physical(model, old.particles, old.magnetic, old.internal_energy)
    h = _exact_rational(phase.last_dt)
    stage = _qni_stage(
        model,
        old.particles,
        old.magnetic,
        old.internal_energy;
        rates = true,
        heat_dt = h,
    )
    opening_energy = _qni_energy(model, old.particles, old.magnetic, old.internal_energy, stage)
    Tuple(opening_energy) == preceding ||
        throw(ArgumentError("quasineutral opening differs from the preceding energy"))
    trial = _qni_step_candidate(model, old, h; opening_stage = stage)
    ions, magnetic, internal = trial.updated
    ion_phase_matches = all(zip(ions, phase.particles)) do (a, b)
        isequal((a.x, a.v), (b.x, b.v))
    end
    physical =
        isequal(magnetic, phase.magnetic) &&
        isequal(internal, phase.internal_energy) &&
        ion_phase_matches
    physical && trial.joule == last_joule && trial.drag_receipt == expected_drag ||
        throw(ArgumentError("quasineutral endpoint or drag work differs from exact RK replay"))
    if conduction !== nothing
        heat = trial.heat
        isequal(heat.nodal_heat, conduction.last_nodal_heat) &&
            heat.entropy == conduction.last_entropy_production &&
            heat.other_internal_work == conduction.last_other_internal_work ||
            throw(ArgumentError("quasineutral conductivity work differs from RK replay"))
    end
    return nothing
end

function _qni_checkpoint_conduction(heat, phase, internal_change)
    heat isa _QuasineutralConduction && length(heat.last_nodal_heat) == length(phase.density) ||
        throw(ArgumentError("quasineutral checkpoint has inconsistent heat receipt storage"))
    last, cumulative = heat.last_entropy_production, heat.cumulative_entropy_production
    other, rounding = heat.last_other_internal_work, heat.last_internal_rounding
    valid(x) = denominator(x) > 0
    all(valid, heat.last_nodal_heat) &&
        all(valid, (last, cumulative, other, rounding)) &&
        0 <= last <= cumulative ||
        throw(ArgumentError("quasineutral checkpoint heat receipts are invalid or unordered"))
    net_heat = sum(heat.last_nodal_heat)
    iszero(net_heat) &&
        internal_change == net_heat + other + rounding &&
        phase.energy.internal - rounding > 0 || throw(
        ArgumentError("quasineutral checkpoint heat receipts violate internal energy balance"),
    )
    if iszero(last)
        all(iszero, heat.last_nodal_heat) ||
            throw(ArgumentError("zero conductive entropy requires zero heat transfer"))
    end
    if iszero(phase.step)
        all(iszero, (last, cumulative, other, rounding)) ||
            throw(ArgumentError("unstepped quasineutral checkpoint cannot carry heat work"))
    elseif phase.step == 1
        last == cumulative ||
            throw(ArgumentError("first quasineutral step must carry its whole entropy receipt"))
    end
    return heat
end

function _qni_checkpoint_joule(last, cumulative, step)
    valid(x) = x isa _QuasineutralQ && denominator(x) > 0
    valid(last) && valid(cumulative) && zero(_QuasineutralQ) <= last <= cumulative ||
        throw(ArgumentError("quasineutral checkpoint Joule receipts are invalid or unordered"))
    if iszero(step)
        iszero(last) && iszero(cumulative) ||
            throw(ArgumentError("unstepped quasineutral checkpoint cannot carry Joule heating"))
    elseif step == 1
        last == cumulative ||
            throw(ArgumentError("first quasineutral step must carry its whole Joule receipt"))
    end
    return last, cumulative
end

function _validate_checkpoint_state(saved, model::QuasineutralInertialHybrid)
    _qni_validate_checkpoint(saved, model)
    return nothing
end

function _restore_checkpoint_state!(model::QuasineutralInertialHybrid, saved)
    _cold_acquire(model)
    try
        phase = _qni_validate_checkpoint(deepcopy(saved), model)
        model._phase[] = phase
        return model
    finally
        _cold_release(model)
    end
end

function save_checkpoint(path::AbstractString, model::QuasineutralInertialHybrid)
    return _save_checkpoint(path, model, _checkpoint_state(model))
end

function load_checkpoint!(model::QuasineutralInertialHybrid, path::AbstractString)
    return _restore_checkpoint_state!(model, deserialize(path))
end

function archive_run(
    path::AbstractString,
    model::QuasineutralInertialHybrid;
    boundary_desc::AbstractString = "periodic 1D quasineutral $(nameof(typeof(model.shape)))",
    normalization::AbstractString = "electron charge -1 and magnetic permeability 1",
    kwargs...,
)
    return _archive_run(
        path,
        model,
        _checkpoint_state(model);
        boundary_desc,
        normalization,
        kwargs...,
    )
end

function load_archive!(model::QuasineutralInertialHybrid, path::AbstractString)
    return _restore_checkpoint_state!(model, load_run(path).state)
end
