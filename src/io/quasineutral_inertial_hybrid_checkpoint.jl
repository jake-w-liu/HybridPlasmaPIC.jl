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

function _qni_checkpoint_schema(model)
    if _qni_frictional(model)
        return _qni_conducting(model) ?
               ((_QNI_FRICTION_CHECKPOINT_FIELDS..., :conduction), 4, _QNI_FRICTION_HEAT_POLICY) :
               (_QNI_FRICTION_CHECKPOINT_FIELDS, 2, _QNI_FRICTION_POLICY)
    end
    return _qni_conducting(model) ?
           ((_QNI_CHECKPOINT_FIELDS..., :conduction), 3, _QNI_HEAT_POLICY) :
           (_QNI_CHECKPOINT_FIELDS, 1, _QNI_POLICY)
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
    if _qni_frictional(model)
        config = merge(config, (collision_rates = model.collision_rates,))
    end
    return _qni_conducting(model) ?
           merge(config, (electron_conductivity = model.electron_conductivity,)) : config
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
    _qni_conducting(model) && (saved = merge(saved, (conduction = state.conduction,)))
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
    )
end

function _qni_checkpoint_conduction(heat, phase, internal_change)
    heat isa _QuasineutralConduction &&
        length(heat.last_nodal_heat) == length(phase.density) ||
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
        phase.energy.internal - rounding > 0 ||
        throw(ArgumentError("quasineutral checkpoint heat receipts violate internal energy balance"))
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
    boundary_desc::AbstractString = "periodic 1D quasineutral CIC",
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
