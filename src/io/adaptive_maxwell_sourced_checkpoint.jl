const _AMS_CHECKPOINT_FIELDS = (
    :integrator,
    :schema_version,
    :field,
    :charge,
    :last_current_work,
)

const _AMS_SUBCYCLE_CHECKPOINT_FIELDS = (_AMS_CHECKPOINT_FIELDS..., :subcycle_policy, :last_subcycle)
const _AMS_SUBCYCLE_CHECKPOINT_POLICY = :equal_global_chained_current_intervals_v1
const _AMS_OHMIC_CHECKPOINT_FIELDS =
    (_AMS_CHECKPOINT_FIELDS..., :material_policy, :material, :last_subcycle)
const _AMS_OHMIC_POLICY = :ohmic_leaf_hodge_midpoint_v1

function _ams_validate_subcycle_checkpoint(field, saved, report)
    e, b = _amv_fields(field, saved.electric, saved.magnetic)
    curl = adaptive_yee_curl(field.topology, e)
    modified = _amv_energies(field, e, b, curl, _exact_rational(saved.last_dt)).modified
    _ams_validate_subcycle(report, saved.time, saved.step, saved.last_dt, modified)
    return nothing
end

function _ams_checkpoint_snapshot(model)
    _ams_storage(model)
    _ams_work(model._field.step, model.last_current_work)
    _ams_material_phase(model)
    report = model._last_subcycle
    material = model._material
    stored = (
        integrator = :adaptive_maxwell_sourced,
        schema_version = material === nothing ? (report === nothing ? 1 : 2) : 3,
        field = _amv_checkpoint_snapshot(model._field),
        charge = copy(_ams_charge(model._field.topology, model._charge)),
        last_current_work = deepcopy(model.last_current_work),
    )
    if material !== nothing
        report === nothing || _ams_validate_subcycle_checkpoint(model._field, stored.field, report)
        record = (
            conductivity = material.conductivity, charge = material.charge,
            last_step = material.last_step, subcycle_work = material.subcycle_work,
        )
        return merge(stored, (
            material_policy = _AMS_OHMIC_POLICY, material = deepcopy(record),
            last_subcycle = deepcopy(report),
        ))
    end
    report === nothing && return stored
    _ams_validate_subcycle_checkpoint(model._field, stored.field, report)
    return merge(
        stored,
        (
            subcycle_policy = _AMS_SUBCYCLE_CHECKPOINT_POLICY,
            last_subcycle = deepcopy(report),
        ),
    )
end

function _ams_validate_material_checkpoint(saved, model::AdaptiveMaxwellSourced{T}) where {T}
    saved.material_policy === _AMS_OHMIC_POLICY ||
        throw(ArgumentError("adaptive Maxwell material checkpoint policy differs"))
    record, field, phase = saved.material, model._field, saved.field
    roles = (:conductivity, :charge, :last_step, :subcycle_work)
    _validate_checkpoint_container(record, roles)
    keys(record) == roles && record.conductivity isa Vector{_CompositeQ} &&
        isequal(record.conductivity, model._material.conductivity) ||
        throw(ArgumentError("adaptive Maxwell conductivity differs from the saved leaf profile"))
    record.charge isa Vector{_CompositeQ} &&
        (record.last_step === nothing || record.last_step isa _AdaptiveOhmicStep{T}) &&
        (record.subcycle_work === nothing || record.subcycle_work isa Vector{_CompositeQ}) ||
        throw(ArgumentError("adaptive Maxwell material checkpoint record types differ"))
    material_charge = _ayt_values(record.charge, length(field.topology.vertices))
    iszero(sum(material_charge)) ||
        throw(ArgumentError("adaptive Maxwell material checkpoint charge must be neutral"))
    last_step, group = record.last_step, saved.last_subcycle
    _ams_material_phase(phase.step, group, material_charge, last_step, record.subcycle_work)

    arrays = Any[record.conductivity, record.charge, phase.electric, phase.magnetic, saved.charge]
    record.subcycle_work === nothing || push!(arrays, record.subcycle_work)
    if last_step !== nothing
        append!(arrays, (last_step.electric_before, last_step.magnetic_before, last_step.charge_before))
        last_step.prescribed_impulse === nothing || push!(arrays, last_step.prescribed_impulse)
    end
    _yee_check_independent_arrays(arrays)
    last_step === nothing && return nothing

    e, b = _amv_fields(field, last_step.electric_before, last_step.magnetic_before)
    before = _ayt_values(last_step.charge_before, length(field.topology.vertices))
    iszero(sum(before)) && (phase.step != 1 || all(iszero, before)) ||
        throw(ArgumentError("adaptive Maxwell material checkpoint preceding charge differs"))
    impulse = last_step.prescribed_impulse
    prescribed_before = if impulse === nothing
        saved.charge
    else
        _ayt_values(impulse, length(field.topology.edges))
        saved.charge + _amv_nodal_divergence(field.topology, impulse)
    end
    candidate, after = _ams_material_candidate(
        field, record.conductivity, before, phase.last_dt, e, b, impulse, (phase.time, phase.step),
    )
    _ams_verify_gauss(
        field, e, candidate.electric_exact, prescribed_before + before, saved.charge + material_charge,
    )
    isequal(candidate.electric, phase.electric) && isequal(candidate.magnetic, phase.magnetic) &&
        after == material_charge && candidate.joule_work == last_step.joule_work &&
        candidate.current_work == saved.last_current_work &&
        candidate.roundoff_work == phase.last_roundoff_work ||
        throw(ArgumentError("adaptive Maxwell material checkpoint failed exact last-step replay"))
    return nothing
end

function _checkpoint_state(model::AdaptiveMaxwellSourced)
    _amv_acquire(model._field)
    try
        return _ams_checkpoint_snapshot(model)
    finally
        _amv_release(model._field)
    end
end

function _validate_checkpoint_state(saved, model::AdaptiveMaxwellSourced; allow_subcycles = true)
    _validate_checkpoint_container(saved, (:schema_version,))
    material = model._material !== nothing
    grouped = !material && allow_subcycles && saved.schema_version === 2
    required = material ? _AMS_OHMIC_CHECKPOINT_FIELDS :
               (grouped ? _AMS_SUBCYCLE_CHECKPOINT_FIELDS : _AMS_CHECKPOINT_FIELDS)
    _validate_checkpoint_container(saved, required)
    keys(saved) == required && saved.integrator === :adaptive_maxwell_sourced &&
        saved.schema_version === (material ? 3 : (grouped ? 2 : 1)) ||
        throw(ArgumentError("adaptive Maxwell sourced checkpoint kind, schema or keys differ"))
    _validate_checkpoint_state(saved.field, model._field)
    if grouped
        saved.subcycle_policy === _AMS_SUBCYCLE_CHECKPOINT_POLICY ||
            throw(ArgumentError("adaptive Maxwell sourced subcycle policy differs"))
        _ams_validate_subcycle_checkpoint(model._field, saved.field, saved.last_subcycle)
    end
    saved.charge isa Vector{_CompositeQ} ||
        throw(ArgumentError("adaptive Maxwell checkpoint nodal charge requires exact cochains"))
    _ams_charge(model._field.topology, saved.charge)
    _ams_work(saved.field.step, saved.last_current_work)
    if material
        if saved.last_subcycle !== nothing
            allow_subcycles ||
                throw(ArgumentError("adaptive Maxwell material checkpoint cannot contain grouped work"))
            _ams_validate_subcycle_checkpoint(model._field, saved.field, saved.last_subcycle)
        end
        _ams_validate_material_checkpoint(saved, model)
    end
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
    report = deepcopy(get(saved, :last_subcycle, nothing))
    material = model._material
    retained = material === nothing ? nothing : deepcopy(saved.material)
    _amv_publish!(model._field, e, b, phase.time, phase.step, phase.last_dt, roundoff)
    _ams_publish_charge!(model, charge, work, report)
    retained === nothing ||
        _ams_publish_material!(material, retained.charge, retained.last_step, retained.subcycle_work)
    return model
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
