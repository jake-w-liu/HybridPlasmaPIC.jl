const _AMS_CHECKPOINT_FIELDS = (:integrator, :schema_version, :field, :charge, :last_current_work)

const _AMS_SUBCYCLE_CHECKPOINT_FIELDS =
    (_AMS_CHECKPOINT_FIELDS..., :subcycle_policy, :last_subcycle)
const _AMS_SUBCYCLE_CHECKPOINT_POLICY = :equal_global_chained_current_intervals_v1
const _AMS_OHMIC_CHECKPOINT_FIELDS =
    (_AMS_CHECKPOINT_FIELDS..., :material_policy, :material, :last_subcycle)
const _AMS_OHMIC_POLICY = :ohmic_leaf_hodge_midpoint_v1
const _AMS_REGRID_CHECKPOINT_FIELDS = (
    :integrator,
    :schema_version,
    :regrid_policy,
    :physical,
    :meshes,
    :regrid_count,
    :mesh_work,
    :last_regrid,
)
const _AMS_REGRID_POLICY = :material_preserving_whitney_rt0_v1

function _ams_validate_subcycle_checkpoint(field, saved, report)
    e, b = _amv_fields(field, saved.electric, saved.magnetic)
    curl = adaptive_yee_curl(field.topology, e)
    modified = _amv_energies(field, e, b, curl, _exact_rational(saved.last_dt)).modified
    _ams_validate_subcycle(report, saved.time, saved.step, saved.last_dt, modified)
    return nothing
end

function _ams_fixed_checkpoint_snapshot(model)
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
            conductivity = material.conductivity,
            charge = material.charge,
            last_step = material.last_step,
            subcycle_work = material.subcycle_work,
        )
        return merge(
            stored,
            (
                material_policy = _AMS_OHMIC_POLICY,
                material = deepcopy(record),
                last_subcycle = deepcopy(report),
            ),
        )
    end
    report === nothing && return stored
    _ams_validate_subcycle_checkpoint(model._field, stored.field, report)
    return merge(
        stored,
        (subcycle_policy = _AMS_SUBCYCLE_CHECKPOINT_POLICY, last_subcycle = deepcopy(report)),
    )
end

function _ams_validate_material_checkpoint(saved, model::AdaptiveMaxwellSourced{T}) where {T}
    saved.material_policy === _AMS_OHMIC_POLICY ||
        throw(ArgumentError("adaptive Maxwell material checkpoint policy differs"))
    record, field, phase = saved.material, model._field, saved.field
    roles = (:conductivity, :charge, :last_step, :subcycle_work)
    _validate_checkpoint_container(record, roles)
    keys(record) == roles &&
        record.conductivity isa Vector{_CompositeQ} &&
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
        append!(
            arrays,
            (last_step.electric_before, last_step.magnetic_before, last_step.charge_before),
        )
        last_step.prescribed_impulse === nothing || push!(arrays, last_step.prescribed_impulse)
    end
    _yee_check_independent_arrays(arrays)
    last_step === nothing && return nothing

    e, b = _amv_fields(field, last_step.electric_before, last_step.magnetic_before)
    before = _ayt_values(last_step.charge_before, length(field.topology.vertices))
    iszero(sum(before)) && (phase.step != 1 || all(iszero, before)) ||
        throw(ArgumentError("adaptive Maxwell material checkpoint preceding charge differs"))
    impulse = last_step.prescribed_impulse
    prescribed_charge = saved.charge::Vector{_CompositeQ}
    prescribed_before = if impulse === nothing
        prescribed_charge
    else
        _ayt_values(impulse, length(field.topology.edges))
        map(+, prescribed_charge, _amv_nodal_divergence(field.topology, impulse))
    end
    candidate, after = _ams_material_candidate(
        field,
        record.conductivity,
        before,
        phase.last_dt,
        e,
        b,
        impulse,
        (phase.time, phase.step),
    )
    _ams_verify_gauss(
        field,
        e,
        candidate.electric_exact,
        map(+, prescribed_before, before),
        map(+, prescribed_charge, material_charge),
    )
    isequal(candidate.electric, phase.electric) &&
        isequal(candidate.magnetic, phase.magnetic) &&
        after == material_charge &&
        candidate.joule_work == last_step.joule_work &&
        candidate.current_work == saved.last_current_work &&
        candidate.roundoff_work == phase.last_roundoff_work ||
        throw(ArgumentError("adaptive Maxwell material checkpoint failed exact last-step replay"))
    return nothing
end

function _ams_checkpoint_snapshot(model)
    history = model._regrid
    history === nothing && return _ams_fixed_checkpoint_snapshot(model)
    _ams_storage(model)
    field = model._field
    _amv_phase(field, field.time, field.step, field.last_dt, field.last_roundoff_work)
    _ams_work(field.step, model.last_current_work)
    _ams_material_phase(model)
    _ams_charge(field.topology, model._charge)
    _ams_validate_regrid_endpoint(model, _ams_stored_modified_energy(field))
    physical =
        history.physical === nothing ? _ams_fixed_checkpoint_snapshot(model) : history.physical
    return deepcopy((
        integrator = :adaptive_maxwell_sourced,
        schema_version = 4,
        regrid_policy = _AMS_REGRID_POLICY,
        physical = physical,
        meshes = history.meshes,
        regrid_count = history.count,
        mesh_work = history.work,
        last_regrid = history.last,
    ))
end

function _checkpoint_state(model::AdaptiveMaxwellSourced)
    _ams_acquire(model)
    try
        return _ams_checkpoint_snapshot(model)
    finally
        _amv_release(model)
    end
end

function _ams_validate_fixed_checkpoint(
    saved,
    model::AdaptiveMaxwellSourced;
    allow_subcycles = true,
)
    _validate_checkpoint_container(saved, (:schema_version,))
    material = model._material !== nothing
    grouped = !material && allow_subcycles && saved.schema_version === 2
    required =
        material ? _AMS_OHMIC_CHECKPOINT_FIELDS :
        (grouped ? _AMS_SUBCYCLE_CHECKPOINT_FIELDS : _AMS_CHECKPOINT_FIELDS)
    _validate_checkpoint_container(saved, required)
    keys(saved) == required &&
        saved.integrator === :adaptive_maxwell_sourced &&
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
            allow_subcycles || throw(
                ArgumentError("adaptive Maxwell material checkpoint cannot contain grouped work"),
            )
            _ams_validate_subcycle_checkpoint(model._field, saved.field, saved.last_subcycle)
        end
        _ams_validate_material_checkpoint(saved, model)
    end
    return nothing
end

function _ams_regrid_checkpoint_mesh(field, saved, ::Type{T}) where {T}
    _validate_checkpoint_container(saved, (:T, :nbase, :lengths, :periodic_axes, :addresses))
    topology = field.topology
    saved.T === T &&
        isequal(saved.nbase, topology.nbase) &&
        isequal(saved.lengths, topology.L) &&
        saved.periodic_axes === topology.periodic_axes &&
        saved.addresses isa Vector{Tuple{Int,NTuple{3,Int}}} &&
        all(a -> a[1] >= 0 && all(>(0), a[2]), saved.addresses) ||
        throw(ArgumentError("adaptive Maxwell regrid checkpoint domain or leaf addresses differ"))
    return _ayt_topology_mesh((
        nbase = saved.nbase,
        L = saved.lengths,
        periodic_axes = saved.periodic_axes,
        addresses = saved.addresses,
    ))
end

function _ams_prepare_regrid_checkpoint(saved, model::AdaptiveMaxwellSourced{T}) where {T}
    _validate_checkpoint_container(saved, _AMS_REGRID_CHECKPOINT_FIELDS)
    keys(saved) == _AMS_REGRID_CHECKPOINT_FIELDS &&
        saved.integrator === :adaptive_maxwell_sourced &&
        saved.schema_version === 4 &&
        saved.regrid_policy === _AMS_REGRID_POLICY &&
        saved.regrid_count isa Int &&
        saved.regrid_count > 0 &&
        saved.mesh_work isa _CompositeQ &&
        isfinite(saved.mesh_work) &&
        saved.last_regrid isa _AdaptiveMaxwellRegridReport{T} &&
        saved.meshes isa Vector{Tuple} &&
        length(saved.meshes) <= saved.regrid_count ||
        throw(ArgumentError("adaptive Maxwell regrid checkpoint policy or work differs"))

    physical = saved.physical
    _validate_checkpoint_container(physical, (:schema_version, :field))
    physical.schema_version in (1, 2, 3) ||
        throw(ArgumentError("adaptive Maxwell regrid requires a fixed physical checkpoint"))
    field = model._field
    mesh = _ams_regrid_checkpoint_mesh(field, physical.field, T)
    current_mesh = _ayt_topology_mesh(field.topology)
    topology = AdaptiveYeeTopology(mesh; legacy_numbering = field.topology.legacy_numbering)
    next = _ams_regrid_model(model, current_mesh, mesh, topology)
    _ams_validate_fixed_checkpoint(physical, next)
    _ams_publish_checkpoint!(next, physical)

    for refinements in saved.meshes
        destination =
            CartesianAMRHierarchy(mesh.nbase, mesh.L, refinements; periodic = mesh.periodic_axes)
        destination.refinements == refinements &&
            destination.addresses != next._field.topology.addresses ||
            throw(ArgumentError("adaptive Maxwell regrid replay requires a canonical changed mesh"))
        _ams_regrid_locked!(next, destination)
    end

    report, replay = saved.last_regrid, next._regrid
    if replay === nothing
        report.after_refinements == mesh.refinements ||
            throw(ArgumentError("adaptive Maxwell regrid report differs from the current mesh"))
        previous = CartesianAMRHierarchy(
            mesh.nbase,
            mesh.L,
            report.before_refinements;
            periodic = mesh.periodic_axes,
        )
        previous.refinements == report.before_refinements ||
            throw(ArgumentError("adaptive Maxwell regrid report has a noncanonical prior mesh"))
        next._regrid = _AdaptiveMaxwellRegridHistory(
            saved.regrid_count,
            deepcopy(saved.mesh_work),
            deepcopy(report),
            nothing,
            Tuple[],
            zero(_CompositeQ),
        )
    else
        matches = all(fieldnames(typeof(report))) do name
            isequal(getfield(report, name), getfield(replay.last, name))
        end
        matches || throw(
            ArgumentError("adaptive Maxwell last regrid does not match exact transfer replay"),
        )
        next._regrid = _AdaptiveMaxwellRegridHistory(
            saved.regrid_count,
            deepcopy(saved.mesh_work),
            replay.last,
            replay.physical,
            replay.meshes,
            replay.physical_energy,
        )
    end
    _ams_validate_regrid_endpoint(next, _ams_stored_modified_energy(next._field))
    return next
end

function _validate_checkpoint_state(saved, model::AdaptiveMaxwellSourced; allow_subcycles = true)
    _validate_checkpoint_container(saved, (:schema_version,))
    if saved.schema_version === 4
        allow_subcycles || throw(
            ArgumentError(
                "embedded adaptive Maxwell checkpoints cannot contain standalone regrids",
            ),
        )
        _ams_prepare_regrid_checkpoint(saved, model)
        return nothing
    end
    return _ams_validate_fixed_checkpoint(saved, model; allow_subcycles)
end

function _ams_restore_locked!(model, saved)
    _ams_storage(model)
    _validate_checkpoint_container(saved, (:schema_version,))
    if saved.schema_version === 4
        next = _ams_prepare_regrid_checkpoint(saved, model)
        return _ams_adopt!(model, next)
    end
    _ams_validate_fixed_checkpoint(saved, model)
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
    retained === nothing || _ams_publish_material!(
        material,
        retained.charge,
        retained.last_step,
        retained.subcycle_work,
    )
    model._regrid = nothing
    return model
end

function _restore_checkpoint_state!(model::AdaptiveMaxwellSourced, saved)
    _ams_acquire(model)
    try
        return _ams_restore_locked!(model, saved)
    finally
        _amv_release(model)
    end
end

"""Atomically save synchronized sourced fields, nodal charge and current work."""
function save_checkpoint(path::AbstractString, model::AdaptiveMaxwellSourced)
    _ams_acquire(model)
    try
        return _save_checkpoint(path, model, _ams_checkpoint_snapshot(model))
    finally
        _amv_release(model)
    end
end

"""
Restore sourced Maxwell fields. Fixed-topology records require a matching
topology. Regridded records require matching domain, speed and physical
material regions and rebuild the saved topology.
"""
function load_checkpoint!(model::AdaptiveMaxwellSourced, path::AbstractString)
    _ams_acquire(model)
    try
        return _ams_restore_locked!(model, deserialize(path))
    finally
        _amv_release(model)
    end
end

function archive_run(
    path::AbstractString,
    model::AdaptiveMaxwellSourced;
    rng_seed::Integer = 0,
    boundary_desc::AbstractString = "adaptive Yee periodic axes $(model._field.topology.periodic_axes)",
    normalization::AbstractString = "epsilon0=1",
    kwargs...,
)
    _ams_acquire(model)
    try
        return _archive_run(
            path,
            model,
            _ams_checkpoint_snapshot(model);
            rng_seed,
            boundary_desc,
            normalization,
            kwargs...,
        )
    finally
        _amv_release(model)
    end
end

function load_archive!(model::AdaptiveMaxwellSourced, path::AbstractString)
    _ams_acquire(model)
    try
        return _ams_restore_locked!(model, load_run(path).state)
    finally
        _amv_release(model)
    end
end
