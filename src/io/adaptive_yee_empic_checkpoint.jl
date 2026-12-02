const _AEP_CHECKPOINT_FIELDS = (
    :integrator,
    :schema_version,
    :mover,
    :sourced,
    :background_density,
    :particles,
    :last_kinetic_change,
)
const _AEP_MOVER_POLICY = :synchronized_boris_whitney_rt0_v1

function _aep_checkpoint_snapshot(model)
    _aep_clock(model)
    _aep_validate_particles(model.coupling, model._particles)
    isequal(_aep_charge(model, model._particles), model._sourced._charge) ||
        throw(ArgumentError("adaptive EMPIC particle and field charge differ"))
    return (
        integrator = :adaptive_yee_empic,
        schema_version = 1,
        mover = _AEP_MOVER_POLICY,
        sourced = _ams_checkpoint_snapshot(model._sourced),
        background_density = deepcopy(model.background_density),
        particles = [deepcopy(_checkpoint_particle_state(ps)) for ps in model._particles],
        last_kinetic_change = deepcopy(model.last_kinetic_change),
    )
end

function _checkpoint_state(model::AdaptiveYeeEMPIC)
    field = model._sourced._field
    _amv_acquire(field)
    try
        return _aep_checkpoint_snapshot(model)
    finally
        _amv_release(field)
    end
end

function _aep_checkpoint_particles(saved, model::AdaptiveYeeEMPIC{T}) where {T}
    _validate_checkpoint_container(saved, _AEP_CHECKPOINT_FIELDS)
    keys(saved) == _AEP_CHECKPOINT_FIELDS &&
        saved.integrator === :adaptive_yee_empic &&
        saved.schema_version === 1 &&
        saved.mover === _AEP_MOVER_POLICY ||
        throw(ArgumentError("adaptive EMPIC checkpoint kind, schema or mover differs"))
    saved.background_density isa _CompositeQ &&
        isequal(saved.background_density, model.background_density) ||
        throw(ArgumentError("adaptive EMPIC checkpoint background density differs"))
    _validate_checkpoint_state(saved.sourced, model._sourced)
    _aep_kinetic_phase(saved.sourced.field.step, saved.last_kinetic_change)
    saved.particles isa Vector ||
        throw(ArgumentError("adaptive EMPIC checkpoint requires an ordered particle vector"))
    particles = _ElectrostaticHostParticle{3,T}[]
    field = saved.sourced.field
    arrays = Any[field.electric, field.magnetic, saved.sourced.charge]
    for record in saved.particles
        _validate_checkpoint_container(record, _CHECKPOINT_PARTICLE_FIELDS)
        keys(record) == _CHECKPOINT_PARTICLE_FIELDS ||
            throw(ArgumentError("adaptive EMPIC checkpoint particle keys differ"))
        ps = _checkpoint_species(record, Val(3), T)
        ps isa _ElectrostaticHostParticle{3,T} ||
            throw(ArgumentError("adaptive EMPIC checkpoint particles require ordinary vectors"))
        push!(particles, ps)
        append!(arrays, _aep_arrays(ps))
    end
    _yee_check_independent_arrays(arrays)
    _aep_validate_particles(model.coupling, particles)
    isequal(_aep_charge(model, particles), saved.sourced.charge) ||
        throw(ArgumentError("adaptive EMPIC checkpoint particle and field charge differ"))
    return particles
end

function _validate_checkpoint_state(saved, model::AdaptiveYeeEMPIC)
    _aep_checkpoint_particles(saved, model)
    return nothing
end

function _aep_restore_locked!(model::AdaptiveYeeEMPIC{T}, saved) where {T}
    _ams_storage(model._sourced)
    record_particles = _aep_checkpoint_particles(saved, model)
    particles = _aep_copy(record_particles, T)
    candidate = _aep_copy(particles, T)
    work = deepcopy(saved.last_kinetic_change)
    _ams_publish_checkpoint!(model._sourced, saved.sourced)
    model._particles, model._candidate = particles, candidate
    model.last_kinetic_change = work
    return model
end

function _restore_checkpoint_state!(model::AdaptiveYeeEMPIC, saved)
    field = model._sourced._field
    _amv_acquire(field)
    try
        return _aep_restore_locked!(model, saved)
    finally
        _amv_release(field)
    end
end

"""Atomically save the synchronized adaptive EMPIC fields and particles."""
function save_checkpoint(path::AbstractString, model::AdaptiveYeeEMPIC)
    field = model._sourced._field
    _amv_acquire(field)
    try
        return _save_checkpoint(path, model, _aep_checkpoint_snapshot(model))
    finally
        _amv_release(field)
    end
end

"""Restore synchronized adaptive EMPIC fields, particles and work receipts."""
function load_checkpoint!(model::AdaptiveYeeEMPIC, path::AbstractString)
    field = model._sourced._field
    _amv_acquire(field)
    try
        return _aep_restore_locked!(model, deserialize(path))
    finally
        _amv_release(field)
    end
end

function archive_run(
    path::AbstractString,
    model::AdaptiveYeeEMPIC;
    boundary_desc::AbstractString = "adaptive Yee periodic axes $(model.coupling.topology.periodic_axes)",
    normalization::AbstractString = "epsilon0=1",
    kwargs...,
)
    field = model._sourced._field
    _amv_acquire(field)
    try
        return _archive_run(
            path,
            model,
            _aep_checkpoint_snapshot(model);
            boundary_desc,
            normalization,
            kwargs...,
        )
    finally
        _amv_release(field)
    end
end

function load_archive!(model::AdaptiveYeeEMPIC, path::AbstractString)
    field = model._sourced._field
    _amv_acquire(field)
    try
        return _aep_restore_locked!(model, load_run(path).state)
    finally
        _amv_release(field)
    end
end
