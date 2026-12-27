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
const _AEP_SPECULAR_CHECKPOINT_FIELDS =
    (_AEP_CHECKPOINT_FIELDS..., :max_wall_contacts, :wall_events)
const _AEP_SPECULAR_MOVER_POLICY = :synchronized_boris_whitney_rt0_specular_v2
const _AEP_REGRID_CHECKPOINT_FIELDS = (
    _AEP_CHECKPOINT_FIELDS...,
    :particle_boundary,
    :max_wall_contacts,
    :wall_events,
    :regrid_count,
    :mesh_work,
    :last_regrid,
)

const _AEP_RESTITUTION_CHECKPOINT_FIELDS = (_AEP_REGRID_CHECKPOINT_FIELDS..., :normal_restitution)
const _AEP_RESTITUTION_MOVER_POLICY = :synchronized_boris_whitney_rt0_restitution_v4
const _AEP_SUBCYCLE_CHECKPOINT_FIELDS =
    (_AEP_RESTITUTION_CHECKPOINT_FIELDS..., :subcycle_policy, :last_subcycle)
const _AEP_SUBCYCLE_CHECKPOINT_POLICY = :synchronized_equal_global_particle_field_intervals_v1
const _AEP_THERMAL_CHECKPOINT_FIELDS =
    (_AEP_SUBCYCLE_CHECKPOINT_FIELDS..., :wall_temperature, :wall_seed, :wall_runtime, :wall_ledger)
const _AEP_THERMAL_MOVER_POLICY = :synchronized_boris_whitney_rt0_thermal_v6
const _AEP_CAPTURE_CHECKPOINT_FIELDS = (_AEP_SUBCYCLE_CHECKPOINT_FIELDS..., :capture)
const _AEP_CAPTURE_MOVER_POLICY = :synchronized_boris_whitney_rt0_capture_v7
const _AEP_DRIFTING_WALL_CHECKPOINT_FIELDS = (_AEP_THERMAL_CHECKPOINT_FIELDS..., :wall_velocity)
const _AEP_DRIFTING_WALL_MOVER_POLICY = :synchronized_boris_whitney_rt0_drifting_thermal_v8
const _AEP_OPEN_CHECKPOINT_FIELDS = (_AEP_CAPTURE_CHECKPOINT_FIELDS..., :emission)
const _AEP_OPEN_MOVER_POLICY = :synchronized_boris_whitney_rt0_opening_emission_v9
const _AEP_THERMAL_INFLOW_CHECKPOINT_FIELDS =
    (_AEP_OPEN_CHECKPOINT_FIELDS..., :thermal_inflow, :thermal_openings, :thermal_schedule)
const _AEP_THERMAL_INFLOW_MOVER_POLICY = :synchronized_boris_whitney_rt0_thermal_inflow_v10
const _AEP_OPEN_CONTACT_MOVER_POLICY = :synchronized_boris_whitney_rt0_opening_contact_v11
const _AEP_THERMAL_INFLOW_CONTACT_MOVER_POLICY =
    :synchronized_boris_whitney_rt0_thermal_inflow_contact_v12
const _AEP_PROFILED_THERMAL_INFLOW_MOVER_POLICY =
    :synchronized_boris_whitney_rt0_profiled_thermal_inflow_contact_v14
const _AEP_PATCHED_THERMAL_INFLOW_MOVER_POLICY =
    :synchronized_boris_whitney_rt0_patched_thermal_inflow_contact_v15
const _AEP_PROFILED_TEMPERATURE_MOVER_POLICY =
    :synchronized_boris_whitney_rt0_profiled_temperature_inflow_contact_v16
const _AEP_PROFILED_DRIFT_MOVER_POLICY =
    :synchronized_boris_whitney_rt0_profiled_drift_inflow_contact_v17
const _AEP_FINITE_THERMAL_INFLOW_MOVER_POLICY =
    :synchronized_boris_whitney_rt0_finite_thermal_stock_v26
const _AEP_MIXED_WALL_CHECKPOINT_FIELDS = (
    _AEP_REGRID_CHECKPOINT_FIELDS...,
    :subcycle_policy,
    :last_subcycle,
    :wall_laws,
    :wall_seed,
    :wall_runtime,
    :wall_ledger,
)
const _AEP_MIXED_SLIP_MOVER_POLICY = :synchronized_boris_whitney_rt0_mixed_slip_v27
const _AEP_SHEATH_MOVER_POLICY = :synchronized_boris_whitney_rt0_sheath_wall_v23
const _AEP_MIXED_WALL_MOVER_POLICY = :synchronized_boris_whitney_rt0_stationary_mixed_wall_v18

function _aep_inflow_checkpoint_configuration(inflow)
    profiled = _ye_profiled_thermal(inflow)
    patched = _aep_patched_thermal(inflow)
    temperature_profiled = _aep_temperature_profiled_thermal(inflow)
    drift_profiled = _aep_drift_profiled_thermal(inflow)
    sources = if profiled || patched || temperature_profiled || drift_profiled
        map(inflow.sources) do source
            saved = merge(
                source,
                (
                    flux = _ye_thermal_checkpoint_flux(source.flux),
                    temperature = _ye_thermal_checkpoint_profile(source.temperature),
                    drift = _ye_thermal_checkpoint_profile(source.drift),
                ),
            )
            patch = get(source, :patch, nothing)
            return patch === nothing ? saved : merge(saved, (patch = patch.bounds,))
        end
    else
        inflow.sources
    end
    finite = _aep_finite_thermal(inflow)
    policy = if finite
        :finite_face_marker_stock_keyed_inner_openings_v1
    elseif drift_profiled
        :piecewise_linear_drift_keyed_inner_openings_v1
    elseif temperature_profiled
        :piecewise_linear_temperature_keyed_inner_openings_v1
    elseif patched
        :exact_rectangular_patch_flux_keyed_inner_openings_v1
    elseif profiled
        :exact_face_piecewise_linear_flux_keyed_inner_openings_v1
    else
        :exact_face_weight_flux_keyed_inner_openings_v1
    end
    config = (
        seed = inflow.seed,
        max_births = inflow.max_births,
        sources = deepcopy(sources),
        policy = policy,
        runtime = _collisional_runtime(),
    )
    return finite ? merge(config, (capacities = inflow.capacities,)) : config
end

function _aep_checkpoint_mover(model; legacy_open = false)
    inflow = model._thermal_inflow
    if legacy_open
        return inflow === nothing ? _AEP_OPEN_MOVER_POLICY : _AEP_THERMAL_INFLOW_MOVER_POLICY
    end
    _aep_finite_thermal(inflow) && return _AEP_FINITE_THERMAL_INFLOW_MOVER_POLICY
    _aep_drift_profiled_thermal(inflow) && return _AEP_PROFILED_DRIFT_MOVER_POLICY
    _aep_temperature_profiled_thermal(inflow) && return _AEP_PROFILED_TEMPERATURE_MOVER_POLICY
    _aep_patched_thermal(inflow) && return _AEP_PATCHED_THERMAL_INFLOW_MOVER_POLICY
    _ye_profiled_thermal(inflow) && return _AEP_PROFILED_THERMAL_INFLOW_MOVER_POLICY
    return inflow !== nothing ? _AEP_THERMAL_INFLOW_CONTACT_MOVER_POLICY :
           _aep_open(model) ? _AEP_OPEN_CONTACT_MOVER_POLICY :
           _aep_capture(model) ? _AEP_CAPTURE_MOVER_POLICY :
           _aep_mixed_slip(model) ? _AEP_MIXED_SLIP_MOVER_POLICY :
           _aep_drifting_wall(model) ? _AEP_DRIFTING_WALL_MOVER_POLICY :
           _aep_has_sheath(model) ? _AEP_SHEATH_MOVER_POLICY :
           _aep_mixed(model) ? _AEP_MIXED_WALL_MOVER_POLICY :
           _aep_thermal(model) ? _AEP_THERMAL_MOVER_POLICY :
           _aep_restitution(model) ? _AEP_RESTITUTION_MOVER_POLICY :
           (_aep_specular(model) ? _AEP_SPECULAR_MOVER_POLICY : _AEP_MOVER_POLICY)
end

function _aep_checkpoint_subcycle(
    model,
    report,
    particles,
    events,
    sourced,
    phase,
    kinetic,
    mesh;
    emission = model._emission,
    trace = model._thermal_openings,
)
    field = phase.field
    e, b = _amv_fields(sourced._field, field.electric, field.magnetic)
    curl = adaptive_yee_curl(sourced._field.topology, e)
    modified = _amv_energies(sourced._field, e, b, curl, _exact_rational(field.last_dt)).modified
    return _aep_validate_subcycle(
        model,
        report,
        particles,
        events,
        field,
        kinetic,
        phase.last_current_work,
        modified,
        mesh;
        emission,
        trace,
    )
end

const _AEP_SELECTIVE_COLLECTOR_FIELDS =
    (:integrator, :schema_version, :policy, :collector_faces, :state)
const _AEP_SELECTIVE_COLLECTOR_POLICY = :first_contact_selected_pec_faces_v19
const _AEP_OHMIC_FIELDS = (:integrator, :schema_version, :policy, :state, :remesh)
const _AEP_OHMIC_POLICY = :particle_and_material_current_weighted_midpoint_v13
const _AEP_OHMIC_ENDPOINT_FIELDS = (:field, :charge, :material_charge, :last_current_work)

function _aep_ohmic_endpoint(sourced)
    _ams_storage(sourced)
    return (
        field = _amv_checkpoint_snapshot(sourced._field),
        charge = copy(_ams_charge(sourced._field.topology, sourced._charge)),
        material_charge = copy(sourced._material.charge),
        last_current_work = deepcopy(sourced.last_current_work),
    )
end

function _aep_checkpoint_snapshot(model)
    model._multirate === nothing || return _aep_multirate_checkpoint(model)
    state = _aep_checkpoint_payload(model)
    if model._sourced._material !== nothing
        state = (
            integrator = :adaptive_yee_empic,
            schema_version = 13,
            policy = _AEP_OHMIC_POLICY,
            state = state,
            remesh = deepcopy(model._ohmic_remesh),
        )
    end
    selector = model.collector_faces
    selector === nothing && return state
    return (
        integrator = :adaptive_yee_empic,
        schema_version = 19,
        policy = _AEP_SELECTIVE_COLLECTOR_POLICY,
        collector_faces = selector,
        state = state,
    )
end

function _aep_checkpoint_payload(model)
    _aep_clock(model)
    specular = _aep_specular(model)
    restitution = _aep_restitution(model)
    thermal = _aep_thermal(model)
    mixed = _aep_mixed(model)
    drifting_wall = _aep_drifting_wall(model)
    open = _aep_open(model)
    absorbing = _aep_capture(model)
    extended_wall = thermal || absorbing || mixed
    wall_trace = _aep_wall_trace(model)
    _aep_validate_particles(
        model.coupling,
        model._particles;
        wall_trace = _aep_resident_wall_trace(model),
    )
    isequal(_aep_charge(model, model._particles), model._sourced._charge) ||
        throw(ArgumentError("adaptive EMPIC particle source and prescribed nodal charge differ"))
    field = model._sourced._field
    emission = model._emission
    inflow, trace = model._thermal_inflow, model._thermal_openings
    opening = _aep_opening_context(model, emission, field.step, model._particles)
    _aep_validate_wall_events(
        model,
        model._wall_events,
        model._particles,
        field.step,
        field.last_dt;
        opening,
    )
    sourced =
        model._ohmic_remesh === nothing ? _ams_checkpoint_snapshot(model._sourced) :
        _aep_ohmic_endpoint(model._sourced)
    dynamic = !iszero(model._regrid_count)
    subcycle = model._last_subcycle
    grouped = subcycle !== nothing
    _aep_validate_emission(
        model,
        emission,
        model._particles,
        model._wall_events,
        subcycle,
        field.step,
        field.last_dt;
        trace,
        replay = true,
    )
    _aep_validate_capture_state(model, model._capture, model._particles, field.step)
    _aep_regrid_phase(
        model.coupling,
        field,
        model._regrid_count,
        model._mesh_work,
        model._last_regrid,
        field.time,
        field.step,
        field.last_dt,
        field.electric,
        field.magnetic,
    )
    version =
        _aep_mixed_slip(model) ? 27 :
        _aep_has_sheath(model) ? 23 :
        mixed ? 18 :
        _aep_finite_thermal(inflow) ? 26 :
        _aep_drift_profiled_thermal(inflow) ? 17 :
        _aep_temperature_profiled_thermal(inflow) ? 16 :
        _aep_patched_thermal(inflow) ? 15 :
        _ye_profiled_thermal(inflow) ? 14 :
        inflow !== nothing ? 12 :
        open ? 11 :
        drifting_wall ? 8 :
        absorbing ? 7 : thermal ? 6 : grouped ? 5 : restitution ? 4 : dynamic ? 3 : specular ? 2 : 1
    state = (
        integrator = :adaptive_yee_empic,
        schema_version = version,
        mover = _aep_checkpoint_mover(model),
        sourced = sourced,
        background_density = deepcopy(model.background_density),
        particles = [deepcopy(_checkpoint_particle_state(ps)) for ps in model._particles],
        last_kinetic_change = deepcopy(model.last_kinetic_change),
    )
    if dynamic || restitution || grouped || extended_wall
        state = merge(
            state,
            (
                particle_boundary = model.particle_boundary,
                max_wall_contacts = wall_trace ? model.max_wall_contacts : nothing,
                wall_events = deepcopy(model._wall_events),
                regrid_count = model._regrid_count,
                mesh_work = deepcopy(model._mesh_work),
                last_regrid = deepcopy(model._last_regrid),
            ),
        )
        if !mixed && (restitution || grouped || extended_wall)
            state = merge(state, (; normal_restitution = deepcopy(model.normal_restitution)))
        end
        if grouped
            _aep_checkpoint_subcycle(
                model,
                subcycle,
                model._particles,
                model._wall_events,
                model._sourced,
                sourced,
                model.last_kinetic_change,
                _aep_mesh_ledger(model),
            )
            state = merge(
                state,
                (
                    subcycle_policy = _AEP_SUBCYCLE_CHECKPOINT_POLICY,
                    last_subcycle = deepcopy(subcycle),
                ),
            )
        elseif extended_wall
            state = merge(state, (subcycle_policy = nothing, last_subcycle = nothing))
        end
        if mixed
            state = merge(
                state,
                (
                    wall_laws = deepcopy(model.wall_laws),
                    wall_seed = model.wall_seed,
                    wall_runtime = model.wall_seed === nothing ? nothing : _collisional_runtime(),
                    wall_ledger = _aep_mixed_wall_ledger(
                        model,
                        (model._wall_events,),
                        model._particles,
                    ),
                ),
            )
            if drifting_wall
                state = merge(state, (wall_velocity = deepcopy(model.wall_velocity),))
            end
        elseif thermal
            state = merge(
                state,
                (
                    wall_temperature = deepcopy(model.wall_temperature),
                    wall_seed = model.wall_seed,
                    wall_runtime = _collisional_runtime(),
                    wall_ledger = _aep_thermal_ledger(model, model._wall_events, model._particles),
                ),
            )
            if drifting_wall
                state = merge(state, (wall_velocity = deepcopy(model.wall_velocity),))
            end
        elseif absorbing
            events = _aep_report_events(subcycle, model._wall_events)
            _aep_validate_capture_history(model._capture, events, model._particles; emission, trace)
            state = merge(state, (capture = deepcopy(model._capture),))
            open && (state = merge(state, (emission = deepcopy(emission),)))
            if inflow !== nothing
                state = merge(
                    state,
                    (
                        thermal_inflow = _aep_inflow_checkpoint_configuration(inflow),
                        thermal_openings = deepcopy(trace),
                        thermal_schedule = _aep_inflow_schedule_receipt(
                            model,
                            field.step,
                            field.last_dt;
                            opening_phase = true,
                        ),
                    ),
                )
            end
        end
        return state
    end
    specular || return state
    return merge(
        state,
        (max_wall_contacts = model.max_wall_contacts, wall_events = deepcopy(model._wall_events)),
    )
end

function _checkpoint_state(model::AdaptiveYeeEMPIC)
    _aep_acquire(model)
    try
        return _aep_checkpoint_snapshot(model)
    finally
        _aep_release(model)
    end
end

function _aep_unpack_checkpoint(saved, model)
    faces = model.collector_faces
    if faces !== nothing
        _validate_checkpoint_container(saved, _AEP_SELECTIVE_COLLECTOR_FIELDS)
        keys(saved) == _AEP_SELECTIVE_COLLECTOR_FIELDS &&
            saved.integrator === :adaptive_yee_empic &&
            saved.schema_version === 19 &&
            saved.policy === _AEP_SELECTIVE_COLLECTOR_POLICY &&
            saved.collector_faces === faces ||
            throw(ArgumentError("adaptive EMPIC checkpoint collector_faces policy differs"))
        saved = saved.state
    end
    model._sourced._material === nothing && return saved, nothing
    _validate_checkpoint_container(saved, _AEP_OHMIC_FIELDS)
    keys(saved) == _AEP_OHMIC_FIELDS &&
        saved.integrator === :adaptive_yee_empic &&
        saved.schema_version === 13 &&
        saved.policy === _AEP_OHMIC_POLICY &&
        (saved.remesh === nothing || saved.remesh isa _AdaptiveYeeOhmicRemesh) ||
        throw(ArgumentError("adaptive EMPIC Ohmic checkpoint schema or policy differs"))
    return saved.state, saved.remesh
end

function _aep_validate_ohmic_endpoint(endpoint, sourced)
    _validate_checkpoint_container(endpoint, _AEP_OHMIC_ENDPOINT_FIELDS)
    keys(endpoint) == _AEP_OHMIC_ENDPOINT_FIELDS ||
        throw(ArgumentError("adaptive EMPIC Ohmic remesh endpoint keys differ"))
    _validate_checkpoint_state(endpoint.field, sourced._field)
    endpoint.charge isa Vector{_CompositeQ} && endpoint.material_charge isa Vector{_CompositeQ} ||
        throw(ArgumentError("adaptive EMPIC Ohmic remesh requires separate exact charge cochains"))
    _ams_charge(sourced._field.topology, endpoint.charge)
    material = _ayt_values(endpoint.material_charge, length(sourced._charge))
    iszero(sum(material)) ||
        throw(ArgumentError("adaptive EMPIC Ohmic remesh material charge must be neutral"))
    return _ams_work(endpoint.field.step, endpoint.last_current_work)
end

function _aep_ohmic_checkpoint_arrays!(arrays, sourced, remesh)
    if remesh !== nothing
        push!(arrays, sourced.material_charge)
        sourced = remesh.physical
        _validate_checkpoint_container(sourced, (:field, :charge, :material))
        _validate_checkpoint_container(sourced.field, (:electric, :magnetic))
        physical_fields = (sourced.field.electric, sourced.field.magnetic, sourced.charge)
        all(value -> value isa Vector, physical_fields) || throw(
            ArgumentError(
                "adaptive EMPIC remesh requires ordinary physical field and charge vectors",
            ),
        )
        append!(arrays, physical_fields)
    end
    material = sourced.material
    _validate_checkpoint_container(material, (:conductivity, :charge, :last_step, :subcycle_work))
    material.conductivity isa Vector{_CompositeQ} &&
        material.charge isa Vector{_CompositeQ} &&
        (material.subcycle_work === nothing || material.subcycle_work isa Vector{_CompositeQ}) ||
        throw(ArgumentError("adaptive EMPIC remesh requires ordinary exact material vectors"))
    append!(arrays, (material.conductivity, material.charge))
    material.subcycle_work === nothing || push!(arrays, material.subcycle_work)
    step = material.last_step
    if step !== nothing
        step isa _AdaptiveOhmicStep ||
            throw(ArgumentError("adaptive EMPIC remesh requires a canonical Ohmic step receipt"))
        append!(arrays, (step.electric_before, step.magnetic_before, step.charge_before))
        step.prescribed_impulse === nothing || push!(arrays, step.prescribed_impulse)
    end
    return nothing
end

function _aep_validate_ohmic_group(physical, subcycle)
    saved = physical.last_subcycle
    expected = subcycle === nothing ? nothing : subcycle.field
    typeof(saved) === typeof(expected) &&
        (saved === nothing || _aep_same_receipt(saved, expected)) ||
        throw(ArgumentError("adaptive EMPIC Ohmic field and particle groups differ"))
    return nothing
end

function _aep_same_receipt(a, b)
    return typeof(a) === typeof(b) &&
           all(key -> isequal(getfield(a, key), getfield(b, key)), fieldnames(typeof(a)))
end

function _aep_replay_ohmic_remesh(
    model::AdaptiveYeeEMPIC{T},
    remesh,
    endpoint,
    particles,
    capture,
    final_mesh,
    ledger,
) where {T}
    0 < length(remesh.meshes) <= ledger.count ||
        throw(ArgumentError("adaptive EMPIC Ohmic remesh history exceeds its mesh phase"))
    physical = remesh.physical
    original = model._sourced
    mesh = _ams_regrid_checkpoint_mesh(original._field, physical.field, T)
    coupling =
        AdaptiveYeeCoupling(mesh; legacy_numbering = model.coupling.topology.legacy_numbering)
    sourced = _ams_regrid_model(original, model.coupling.mesh, mesh, coupling.topology)
    _ams_validate_fixed_checkpoint(physical, sourced)
    capture = _aep_regrid_capture(capture, coupling, sourced._field)
    wall_trace = _aep_resident_wall_trace(model)
    density = model.background_density
    charge =
        _aep_charge(coupling, _aep_background(coupling, density), particles, wall_trace, capture)
    isequal(charge, physical.charge) || throw(
        ArgumentError(
            "adaptive EMPIC original Ohmic step differs from its prescribed nodal charge",
        ),
    )
    _ams_publish_checkpoint!(sourced, physical)

    work = zero(_CompositeQ)
    report = nothing
    for refinements in remesh.meshes
        next = CartesianAMRHierarchy(mesh.nbase, mesh.L, refinements; periodic = mesh.periodic_axes)
        isequal(next.refinements, refinements) && !isequal(mesh.refinements, refinements) || throw(
            ArgumentError("adaptive EMPIC Ohmic remesh requires a changed canonical hierarchy"),
        )
        f = sourced._field
        fields = _amv_fields(f, f.electric, f.magnetic)
        staged = _aep_transfer_state(
            coupling,
            sourced,
            fields,
            particles,
            capture,
            density,
            wall_trace,
            next,
        )
        coupling, sourced, capture = staged.coupling, staged.sourced, staged.capture
        mesh, report = next, staged.report
        work += report.field_after - report.field_before
    end
    isequal(mesh.refinements, final_mesh.refinements) &&
        _aep_same_receipt(report, ledger.last) &&
        (length(remesh.meshes) < ledger.count || work == ledger.work) || throw(
        ArgumentError("adaptive EMPIC Ohmic remesh replay differs from the saved mesh ledger"),
    )
    isequal(_aep_ohmic_endpoint(sourced), endpoint) ||
        throw(ArgumentError("adaptive EMPIC Ohmic remesh replay differs from the saved endpoint"))
    return sourced
end

function _aep_checkpoint_particles(saved, model::AdaptiveYeeEMPIC{T}) where {T}
    specular = _aep_specular(model)
    restitution = _aep_restitution(model)
    thermal = _aep_thermal(model)
    mixed = _aep_mixed(model)
    drifting_wall = _aep_drifting_wall(model)
    open = _aep_open(model)
    absorbing = _aep_capture(model)
    extended_wall = thermal || absorbing || mixed
    wall_trace = _aep_wall_trace(model)
    saved, remesh = _aep_unpack_checkpoint(saved, model)
    ohmic = model._sourced._material !== nothing
    _validate_checkpoint_container(saved, (:schema_version,))
    dynamic = !extended_wall && !restitution && saved.schema_version === 3
    legacy_group = !extended_wall && saved.schema_version === 5
    mesh_receipt = dynamic || restitution || legacy_group || extended_wall
    inflow = model._thermal_inflow
    profiled = _ye_profiled_thermal(inflow)
    patched = _aep_patched_thermal(inflow)
    temperature_profiled = _aep_temperature_profiled_thermal(inflow)
    drift_profiled = _aep_drift_profiled_thermal(inflow)
    finite = _aep_finite_thermal(inflow)
    legacy_open =
        open &&
        model.collector_faces === nothing &&
        !profiled &&
        !patched &&
        !temperature_profiled &&
        !drift_profiled &&
        !finite &&
        saved.schema_version === (inflow === nothing ? 9 : 10)
    version =
        _aep_mixed_slip(model) ? 27 :
        _aep_has_sheath(model) ? 23 :
        mixed ? 18 :
        finite ? 26 :
        drift_profiled ? 17 :
        temperature_profiled ? 16 :
        patched ? 15 :
        profiled ? 14 :
        legacy_open ? (inflow === nothing ? 9 : 10) :
        inflow !== nothing ? 12 :
        open ? 11 :
        drifting_wall ? 8 :
        absorbing ? 7 :
        thermal ? 6 : legacy_group ? 5 : restitution ? 4 : dynamic ? 3 : specular ? 2 : 1
    required = if mixed
        drifting_wall ? (_AEP_MIXED_WALL_CHECKPOINT_FIELDS..., :wall_velocity) :
        _AEP_MIXED_WALL_CHECKPOINT_FIELDS
    elseif inflow !== nothing
        _AEP_THERMAL_INFLOW_CHECKPOINT_FIELDS
    elseif open
        _AEP_OPEN_CHECKPOINT_FIELDS
    elseif drifting_wall
        _AEP_DRIFTING_WALL_CHECKPOINT_FIELDS
    elseif absorbing
        _AEP_CAPTURE_CHECKPOINT_FIELDS
    elseif thermal
        _AEP_THERMAL_CHECKPOINT_FIELDS
    elseif legacy_group
        _AEP_SUBCYCLE_CHECKPOINT_FIELDS
    elseif restitution
        _AEP_RESTITUTION_CHECKPOINT_FIELDS
    elseif dynamic
        _AEP_REGRID_CHECKPOINT_FIELDS
    else
        specular ? _AEP_SPECULAR_CHECKPOINT_FIELDS : _AEP_CHECKPOINT_FIELDS
    end
    _validate_checkpoint_container(saved, required)
    keys(saved) == required &&
        saved.integrator === :adaptive_yee_empic &&
        saved.schema_version === version &&
        saved.mover === _aep_checkpoint_mover(model; legacy_open) ||
        throw(ArgumentError("adaptive EMPIC checkpoint kind, schema or mover differs"))
    if mesh_receipt
        saved.particle_boundary === model.particle_boundary &&
            saved.max_wall_contacts === (wall_trace ? model.max_wall_contacts : nothing) ||
            throw(ArgumentError("adaptive EMPIC checkpoint particle boundary differs"))
    elseif specular
        saved.max_wall_contacts === model.max_wall_contacts ||
            throw(ArgumentError("adaptive EMPIC checkpoint wall contact budget differs"))
    end
    grouped = legacy_group || (extended_wall && saved.last_subcycle !== nothing)
    if inflow !== nothing
        expected = _aep_inflow_checkpoint_configuration(inflow)
        typeof(saved.thermal_inflow) === typeof(expected) &&
            isequal(saved.thermal_inflow, expected) || throw(
            ArgumentError(
                "adaptive EMPIC checkpoint thermal inflow configuration or RNG runtime differs",
            ),
        )
    end
    if mixed
        runtime = model.wall_seed === nothing ? nothing : _collisional_runtime()
        typeof(saved.wall_laws) === typeof(model.wall_laws) &&
            isequal(saved.wall_laws, model.wall_laws) &&
            saved.wall_seed === model.wall_seed &&
            isequal(saved.wall_runtime, runtime) ||
            throw(ArgumentError("adaptive EMPIC mixed wall law, seed or RNG runtime differs"))
    elseif thermal
        saved.wall_temperature isa _AdaptiveYeeFaceVectors &&
            isequal(saved.wall_temperature, model.wall_temperature) &&
            saved.wall_seed === model.wall_seed &&
            isequal(saved.wall_runtime, _collisional_runtime()) || throw(
            ArgumentError(
                "adaptive EMPIC checkpoint thermal wall configuration or RNG runtime differs",
            ),
        )
    end
    if drifting_wall
        saved.wall_velocity isa _AdaptiveYeeFaceVectors &&
            isequal(saved.wall_velocity, model.wall_velocity) ||
            throw(ArgumentError("adaptive EMPIC checkpoint tangential wall velocity differs"))
    end
    if extended_wall
        (grouped || saved.subcycle_policy === nothing) ||
            throw(ArgumentError("adaptive EMPIC checkpoint has dangling wall subcycle policy"))
    end
    if !mixed && (restitution || grouped || extended_wall)
        saved.normal_restitution isa typeof(model.normal_restitution) &&
            isequal(saved.normal_restitution, model.normal_restitution) ||
            throw(ArgumentError("adaptive EMPIC checkpoint wall restitution coefficients differ"))
    end
    saved.background_density isa _CompositeQ &&
        isequal(saved.background_density, model.background_density) ||
        throw(ArgumentError("adaptive EMPIC checkpoint background density differs"))
    coupling, sourced, background = model.coupling, model._sourced, model._background
    count, work, report = 0, zero(_CompositeQ), nothing
    if mesh_receipt
        count, work, report = saved.regrid_count, saved.mesh_work, saved.last_regrid
        count isa Int &&
            (count > 0 || ((restitution || grouped || extended_wall) && iszero(count))) &&
            (iszero(count) ? report === nothing : report isa _AdaptiveYeeRegridReport{T}) ||
            throw(ArgumentError("adaptive EMPIC regrid checkpoint receipt differs"))
        if !iszero(count) && !isequal(report.after_refinements, coupling.mesh.refinements)
            mesh = coupling.mesh
            replacement = CartesianAMRHierarchy(
                mesh.nbase,
                mesh.L,
                report.after_refinements;
                periodic = mesh.periodic_axes,
            )
            coupling = AdaptiveYeeCoupling(
                replacement;
                legacy_numbering = model.coupling.topology.legacy_numbering,
            )
            # Map the destination's configured physical regions to the saved
            # mesh before the nested field checkpoint compares coefficients.
            sourced = _ams_regrid_model(sourced, mesh, replacement, coupling.topology)
            background = _aep_background(coupling, model.background_density)
        end
    end
    if remesh === nothing
        _ams_validate_fixed_checkpoint(saved.sourced, sourced; allow_subcycles = ohmic)
    else
        _aep_validate_ohmic_endpoint(saved.sourced, sourced)
    end
    _aep_kinetic_phase(saved.sourced.field.step, saved.last_kinetic_change)
    saved.particles isa Vector ||
        throw(ArgumentError("adaptive EMPIC checkpoint requires an ordered particle vector"))
    particles = _ElectrostaticHostParticle{3,T}[]
    field = saved.sourced.field
    arrays = Any[field.electric, field.magnetic, saved.sourced.charge]
    ohmic && _aep_ohmic_checkpoint_arrays!(arrays, saved.sourced, remesh)
    events = (wall_trace || mesh_receipt) ? saved.wall_events : _AdaptiveYeeWallEvent{T}[]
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
    _aep_validate_particles(coupling, particles; wall_trace = _aep_resident_wall_trace(model))
    capture = absorbing ? saved.capture : nothing
    emission = open ? saved.emission : nothing
    trace = inflow === nothing ? nothing : saved.thermal_openings
    if inflow !== nothing
        (field.step == 0 ? trace === nothing : trace isa _AdaptiveYeeOpeningTrace{T}) ||
            throw(ArgumentError("adaptive EMPIC checkpoint thermal opening phase differs"))
        _aep_thermal_inflow_populations(inflow, particles)
        schedule =
            _aep_inflow_schedule_receipt(model, field.step, field.last_dt; opening_phase = true)
        typeof(saved.thermal_schedule) === typeof(schedule) &&
            isequal(saved.thermal_schedule, schedule) ||
            throw(ArgumentError("adaptive EMPIC checkpoint thermal count or carry differs"))
        if trace !== nothing
            push!(arrays, trace.batches)
            append!(arrays, (batch.rows for batch in trace.batches))
        end
    end
    if open
        emission isa _AdaptiveYeeEmissionState{T} ||
            throw(ArgumentError("adaptive EMPIC checkpoint emission ledger differs"))
        append!(arrays, (emission.counts, emission.charge, emission.faces, emission.opening))
    end
    _aep_validate_capture_state(
        model,
        capture,
        particles,
        field.step;
        coupling,
        field = sourced._field,
        emission,
    )
    if capture !== nothing
        append!(
            arrays,
            (
                capture.charge,
                capture.initial_counts,
                capture.initial_charge,
                capture.counts,
                capture.population_charge,
                capture.faces,
            ),
        )
    end
    opening = _aep_opening_context(model, emission, field.step, particles; trace)
    _aep_validate_wall_events(model, events, particles, field.step, field.last_dt; opening)
    if mixed
        ledger = _aep_mixed_wall_ledger(model, (events,), particles)
        typeof(saved.wall_ledger) === typeof(ledger) && isequal(saved.wall_ledger, ledger) ||
            throw(ArgumentError("adaptive EMPIC mixed wall heat, impulse or rounding differs"))
    elseif thermal
        ledger = _aep_thermal_ledger(model, events, particles)
        typeof(saved.wall_ledger) === typeof(ledger) && isequal(saved.wall_ledger, ledger) ||
            throw(ArgumentError("adaptive EMPIC checkpoint thermal wall heat or impulse differs"))
    end
    push!(arrays, events)
    subcycle = nothing
    if grouped
        saved.subcycle_policy === _AEP_SUBCYCLE_CHECKPOINT_POLICY &&
            saved.last_subcycle isa _AdaptiveYeeSubcycleReport{T} ||
            throw(ArgumentError("adaptive EMPIC checkpoint subcycle policy or history differs"))
        # This read-only history is validated below and detached separately
        # from the live fields, particles and final inner wall records.
        subcycle = saved.last_subcycle
    end
    _yee_check_independent_arrays(arrays)
    charge = _aep_charge(coupling, background, particles, _aep_resident_wall_trace(model), capture)
    isequal(charge, saved.sourced.charge) || throw(
        ArgumentError(
            "adaptive EMPIC checkpoint particle source and prescribed nodal charge differ",
        ),
    )
    if ohmic
        if remesh !== nothing
            sourced = _aep_replay_ohmic_remesh(
                model,
                remesh,
                saved.sourced,
                particles,
                capture,
                coupling.mesh,
                (; count, work, last = report),
            )
        end
        physical = remesh === nothing ? saved.sourced : remesh.physical
        _aep_validate_ohmic_group(physical, subcycle)
    end
    _aep_regrid_phase(
        coupling,
        sourced._field,
        count,
        work,
        report,
        field.time,
        field.step,
        field.last_dt,
        field.electric,
        field.magnetic,
    )
    if grouped
        _aep_checkpoint_subcycle(
            model,
            subcycle,
            particles,
            events,
            sourced,
            saved.sourced,
            saved.last_kinetic_change,
            (; count, work, last = report);
            emission,
            trace,
        )
    end
    _aep_validate_emission(
        model,
        emission,
        particles,
        events,
        subcycle,
        field.step,
        field.last_dt;
        trace,
        replay = true,
        opening_capture = !legacy_open,
    )
    _aep_validate_capture_history(
        capture,
        _aep_report_events(subcycle, events),
        particles;
        emission,
        trace,
    )
    return (;
        particles,
        events,
        coupling,
        sourced,
        background,
        count,
        work,
        report,
        subcycle,
        capture,
        emission,
        trace,
        remesh,
        saved,
    )
end

function _validate_checkpoint_state(saved, model::AdaptiveYeeEMPIC)
    if model._multirate === nothing
        _aep_checkpoint_particles(saved, model)
    else
        _aep_validate_multirate_checkpoint(saved, model)
    end
    return nothing
end

function _aep_restore_locked!(model::AdaptiveYeeEMPIC{T}, saved) where {T}
    model._multirate === nothing || return _aep_restore_multirate!(model, saved)
    _ams_storage(model._sourced)
    incoming = _aep_checkpoint_particles(saved, model)
    particles = _aep_copy(incoming.particles, T)
    candidate = _aep_copy(particles, T)
    work = deepcopy(incoming.saved.last_kinetic_change)
    events = deepcopy(incoming.events)
    mesh_work, report = deepcopy(incoming.work), deepcopy(incoming.report)
    subcycle = deepcopy(incoming.subcycle)
    capture = deepcopy(incoming.capture)
    emission = deepcopy(incoming.emission)
    trace = deepcopy(incoming.trace)
    remesh = deepcopy(incoming.remesh)
    remesh === nothing && _ams_publish_checkpoint!(incoming.sourced, incoming.saved.sourced)
    model.coupling, model._sourced, model._background =
        incoming.coupling, incoming.sourced, incoming.background
    model._particles, model._candidate = particles, candidate
    model._wall_events = events
    model._capture = capture
    model._emission = emission
    model._thermal_openings = trace
    empty!(model._candidate_wall_events)
    model.last_kinetic_change = work
    model._regrid_count, model._mesh_work, model._last_regrid = incoming.count, mesh_work, report
    model._last_subcycle, model._subcycle_stage = subcycle, nothing
    model._ohmic_remesh = remesh
    return model
end

include("adaptive_yee_empic_multirate_checkpoint.jl")

function _restore_checkpoint_state!(model::AdaptiveYeeEMPIC, saved)
    _aep_acquire(model)
    try
        return _aep_restore_locked!(model, saved)
    finally
        _aep_release(model)
    end
end

"""Atomically save the synchronized adaptive EMPIC fields and particles."""
function save_checkpoint(path::AbstractString, model::AdaptiveYeeEMPIC)
    _aep_acquire(model)
    try
        return _save_checkpoint(path, model, _aep_checkpoint_snapshot(model))
    finally
        _aep_release(model)
    end
end

"""Restore synchronized adaptive EMPIC fields, particles and work receipts."""
function load_checkpoint!(model::AdaptiveYeeEMPIC, path::AbstractString)
    _aep_acquire(model)
    try
        return _aep_restore_locked!(model, deserialize(path))
    finally
        _aep_release(model)
    end
end

function archive_run(
    path::AbstractString,
    model::AdaptiveYeeEMPIC;
    boundary_desc::AbstractString = "adaptive Yee periodic axes $(model.coupling.topology.periodic_axes)",
    normalization::AbstractString = "epsilon0=1",
    kwargs...,
)
    _aep_acquire(model)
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
        _aep_release(model)
    end
end

function load_archive!(model::AdaptiveYeeEMPIC, path::AbstractString)
    _aep_acquire(model)
    try
        return _aep_restore_locked!(model, load_run(path).state)
    finally
        _aep_release(model)
    end
end
