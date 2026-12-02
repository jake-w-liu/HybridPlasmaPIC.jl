const _AMS_CHECKPOINT_FIELDS = (
    :integrator,
    :schema_version,
    :field,
    :charge,
    :last_current_work,
)

function _ams_checkpoint_snapshot(model)
    _ams_storage(model)
    _ams_work(model._field.step, model.last_current_work)
    return (
        integrator = :adaptive_maxwell_sourced,
        schema_version = 1,
        field = _amv_checkpoint_snapshot(model._field),
        charge = copy(_ams_charge(model._field.topology, model._charge)),
        last_current_work = deepcopy(model.last_current_work),
    )
end

function _checkpoint_state(model::AdaptiveMaxwellSourced)
    _amv_acquire(model._field)
    try
        return _ams_checkpoint_snapshot(model)
    finally
        _amv_release(model._field)
    end
end

function _validate_checkpoint_state(saved, model::AdaptiveMaxwellSourced)
    _validate_checkpoint_container(saved, _AMS_CHECKPOINT_FIELDS)
    keys(saved) == _AMS_CHECKPOINT_FIELDS &&
        saved.integrator === :adaptive_maxwell_sourced &&
        saved.schema_version === 1 ||
        throw(ArgumentError("adaptive Maxwell sourced checkpoint kind or keys differ"))
    _validate_checkpoint_state(saved.field, model._field)
    saved.charge isa Vector{_CompositeQ} ||
        throw(ArgumentError("adaptive Maxwell checkpoint nodal charge requires exact cochains"))
    _ams_charge(model._field.topology, saved.charge)
    _ams_work(saved.field.step, saved.last_current_work)
    return nothing
end

function _ams_restore_locked!(model, saved)
    _ams_storage(model)
    _validate_checkpoint_state(saved, model)
    return _ams_publish_checkpoint!(model, saved)
end

function _ams_publish_checkpoint!(model, saved)
    phase = saved.field
    e, b, charge = copy(phase.electric), copy(phase.magnetic), copy(saved.charge)
    work = deepcopy(saved.last_current_work)
    roundoff = deepcopy(phase.last_roundoff_work)
    _amv_publish!(model._field, e, b, phase.time, phase.step, phase.last_dt, roundoff)
    return _ams_publish_charge!(model, charge, work)
end

function _restore_checkpoint_state!(model::AdaptiveMaxwellSourced, saved)
    _amv_acquire(model._field)
    try
        return _ams_restore_locked!(model, saved)
    finally
        _amv_release(model._field)
    end
end

"""Atomically save synchronized sourced fields, nodal charge and current work."""
function save_checkpoint(path::AbstractString, model::AdaptiveMaxwellSourced)
    _amv_acquire(model._field)
    try
        return _save_checkpoint(path, model, _ams_checkpoint_snapshot(model))
    finally
        _amv_release(model._field)
    end
end

"""Restore a sourced adaptive Maxwell checkpoint with matching topology and speed."""
function load_checkpoint!(model::AdaptiveMaxwellSourced, path::AbstractString)
    _amv_acquire(model._field)
    try
        return _ams_restore_locked!(model, deserialize(path))
    finally
        _amv_release(model._field)
    end
end

function archive_run(
    path::AbstractString,
    model::AdaptiveMaxwellSourced;
    boundary_desc::AbstractString = "adaptive Yee periodic axes $(model._field.topology.periodic_axes)",
    normalization::AbstractString = "epsilon0=1",
    kwargs...,
)
    _amv_acquire(model._field)
    try
        return _archive_run(
            path,
            model,
            _ams_checkpoint_snapshot(model);
            boundary_desc,
            normalization,
            kwargs...,
        )
    finally
        _amv_release(model._field)
    end
end

function load_archive!(model::AdaptiveMaxwellSourced, path::AbstractString)
    _amv_acquire(model._field)
    try
        return _ams_restore_locked!(model, load_run(path).state)
    finally
        _amv_release(model._field)
    end
end
