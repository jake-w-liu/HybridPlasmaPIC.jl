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

_qni_checkpoint_config(model) = (
    T = typeof(model.electron_mass),
    cells = model.g.n,
    lengths = model.g.L,
    electron_mass = model.electron_mass,
    guide_field = model.guide_field,
    nfloor = model.nfloor,
    adiabatic_index = model.adiabatic_index,
    species = model._species_binding,
)

function _qni_checkpoint_locked(model)
    state = _qni_state(model)
    return deepcopy((
        integrator = :quasineutral_inertial_hybrid,
        schema_version = 1,
        integrator_policy = :periodic_cic_differentiated_current_rk4_v1,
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
    ))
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
    _validate_checkpoint_container(saved, _QNI_CHECKPOINT_FIELDS)
    keys(saved) == _QNI_CHECKPOINT_FIELDS &&
        saved.integrator === :quasineutral_inertial_hybrid &&
        saved.schema_version === 1 &&
        saved.integrator_policy === :periodic_cic_differentiated_current_rk4_v1 ||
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
    )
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
