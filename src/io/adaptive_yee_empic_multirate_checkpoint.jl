const _AEP_MULTIRATE_POLICY = :yee_whitney_particle_dyadic_maxwell_interval_currents_v1
const _AEP_MULTIRATE_REFLECTING_POLICY =
    :yee_whitney_particle_dyadic_maxwell_reflecting_intervals_v1
const _AEP_MULTIRATE_SLIP_POLICY = :yee_whitney_particle_dyadic_maxwell_mixed_slip_intervals_v1
const _AEP_MULTIRATE_SHEATH_POLICY = :yee_whitney_particle_dyadic_maxwell_sheath_intervals_v1
const _AEP_MULTIRATE_DIFFUSE_POLICY = :yee_whitney_particle_dyadic_maxwell_diffuse_intervals_v1
const _AEP_MULTIRATE_FIELDS = (
    :integrator,
    :schema_version,
    :policy,
    :configuration,
    :field,
    :background_density,
    :charge,
    :particles,
    :initial_energy,
    :ledger,
    :last_current_work,
    :last_kinetic_change,
    :latest,
)
const _AEP_MULTIRATE_OPENING_FIELDS = (:electric, :magnetic, :particles, :intervals, :work, :ledger)

function _aep_multirate_checkpoint_policy(model)
    _aep_mixed_slip(model) && return (28, _AEP_MULTIRATE_SLIP_POLICY)
    _aep_has_sheath(model) && return (24, _AEP_MULTIRATE_SHEATH_POLICY)
    _aep_multirate_diffuse_wall(model) && return (22, _AEP_MULTIRATE_DIFFUSE_POLICY)
    _aep_wall_trace(model) && return (21, _AEP_MULTIRATE_REFLECTING_POLICY)
    return 20, _AEP_MULTIRATE_POLICY
end

function _aep_multirate_wire_configuration(model)
    mode = model._multirate
    cfg = (dt = mode.dt, fast_dt = mode.fast_dt, level_intervals = _aep_multirate_layout(mode))
    _aep_wall_trace(model) || return cfg
    wall = (
        policy = model.particle_boundary,
        max_contacts = model.max_wall_contacts,
        normal_restitution = model.normal_restitution,
    )
    if _aep_multirate_diffuse_wall(model)
        wall = merge(
            wall,
            (
                laws = model.wall_laws,
                temperature = model.wall_temperature,
                velocity = model.wall_velocity,
                seed = model.wall_seed,
                runtime = model.wall_seed === nothing ? nothing : _collisional_runtime(),
            ),
        )
    end
    return merge(cfg, (; wall))
end

function _aep_multirate_local_snapshot(model)
    sourced, mode = model._sourced, model._multirate
    reflecting = _aep_wall_trace(model)
    version, policy = _aep_multirate_checkpoint_policy(model)
    opening = mode.latest
    latest = if opening === nothing
        nothing
    else
        (
            electric = copy(opening.electric),
            magnetic = copy(opening.magnetic),
            particles = [deepcopy(_checkpoint_particle_state(ps)) for ps in opening.particles],
            intervals = deepcopy(opening.intervals),
            work = deepcopy(opening.work),
            ledger = deepcopy(opening.ledger),
        )
    end
    if reflecting && latest !== nothing
        latest = merge(latest, (; wall_intervals = deepcopy(opening.wall_intervals)))
    end
    return (
        integrator = :adaptive_yee_empic,
        schema_version = version,
        policy = policy,
        configuration = deepcopy(_aep_multirate_wire_configuration(model)),
        field = _amv_checkpoint_snapshot(sourced._field),
        background_density = deepcopy(model.background_density),
        charge = deepcopy(sourced._charge),
        particles = [deepcopy(_checkpoint_particle_state(ps)) for ps in model._particles],
        initial_energy = deepcopy(mode.initial_energy),
        ledger = deepcopy(_aep_multirate_ledger(mode)),
        last_current_work = deepcopy(sourced.last_current_work),
        last_kinetic_change = deepcopy(model.last_kinetic_change),
        latest = latest,
    )
end

function _aep_multirate_checkpoint_populations(
    records,
    model::AdaptiveYeeEMPIC{T},
    arrays,
) where {T}
    records isa Vector && all(i -> isassigned(records, i), eachindex(records)) || throw(
        ArgumentError("adaptive EMPIC multirate checkpoint requires an ordered particle vector"),
    )
    particles = _ElectrostaticHostParticle{3,T}[]
    for record in records
        _validate_checkpoint_container(record, _CHECKPOINT_PARTICLE_FIELDS)
        keys(record) == _CHECKPOINT_PARTICLE_FIELDS ||
            throw(ArgumentError("adaptive EMPIC multirate checkpoint particle keys differ"))
        ps = _checkpoint_species(record, Val(3), T)
        ps isa _ElectrostaticHostParticle{3,T} || throw(
            ArgumentError("adaptive EMPIC multirate checkpoint requires ordinary particle vectors"),
        )
        push!(particles, ps)
        append!(arrays, _aep_arrays(ps))
    end
    _aep_validate_particles(model.coupling, particles; wall_trace = _aep_resident_wall_trace(model))
    return particles
end

function _aep_multirate_checkpoint_wall_intervals!(
    model::AdaptiveYeeEMPIC{T},
    intervals,
    arrays,
) where {T}
    layout =
        _aep_multirate_diffuse_wall(model) ? Vector{_AdaptiveYeeMultirateDiffuseInterval{T}} :
        Vector{_AdaptiveYeeMultirateWallInterval{T}}
    intervals isa layout &&
        length(intervals) == model._multirate.substeps &&
        all(i -> isassigned(intervals, i), eachindex(intervals)) ||
        throw(ArgumentError("adaptive EMPIC multirate checkpoint wall interval layout differs"))
    push!(arrays, intervals)
    expected = if _aep_thermal(model)
        Vector{_AdaptiveYeeThermalEvent{T}}
    elseif _aep_mixed(model)
        Vector{_AdaptiveYeeMixedWallEvent}
    elseif _aep_restitution(model)
        Vector{_AdaptiveYeeRestitutionEvent}
    else
        Vector{_AdaptiveYeeWallEvent{T}}
    end
    for interval in intervals
        events = interval.events
        events isa expected &&
            length(events) <= model.max_wall_contacts &&
            all(i -> isassigned(events, i), eachindex(events)) &&
            0 <= interval.work.wall_contact_count <= model.max_wall_contacts ||
            throw(ArgumentError("adaptive EMPIC multirate checkpoint wall events or budget differ"))
        isempty(events) || push!(arrays, events)
    end
    return nothing
end

function _aep_multirate_same_wall_interval(saved, replay)
    a, b = saved.events, replay.events
    return isequal(saved.work, replay.work) &&
           length(a) == length(b) &&
           all(i -> _aep_same_wall_event(a[i], b[i]), eachindex(a))
end

function _aep_validate_multirate_local(
    saved,
    model::AdaptiveYeeEMPIC{T},
    base,
    mesh_work,
    arrays,
) where {T}
    mode, field = model._multirate, model._sourced._field
    reflecting = _aep_wall_trace(model)
    version, policy = _aep_multirate_checkpoint_policy(model)
    expected = _aep_multirate_wire_configuration(model)
    _validate_checkpoint_container(saved, _AEP_MULTIRATE_FIELDS)
    keys(saved) == _AEP_MULTIRATE_FIELDS &&
        saved.integrator === :adaptive_yee_empic &&
        saved.schema_version === version &&
        saved.policy === policy &&
        typeof(saved.configuration) === typeof(expected) &&
        isequal(saved.configuration, expected) &&
        saved.background_density isa _CompositeQ &&
        isequal(saved.background_density, model.background_density) ||
        throw(ArgumentError("adaptive EMPIC multirate checkpoint configuration differs"))
    endpoint = saved.field
    _validate_checkpoint_state(endpoint, field)
    count = _aep_multirate_macros(mode, endpoint.step, endpoint.last_dt, saved.latest)
    # Bound the last stream address before any wall replay on this segment.
    Base.checked_add(base.finest_step, endpoint.step)
    _ams_work(endpoint.step, saved.last_current_work)
    _aep_kinetic_phase(endpoint.step, saved.last_kinetic_change)
    saved.initial_energy isa _CompositeQ &&
        isfinite(saved.initial_energy) &&
        saved.initial_energy >= 0 &&
        saved.ledger isa _AdaptiveYeeMultirateLedger &&
        all(isfinite, saved.ledger) &&
        saved.charge isa Vector{_CompositeQ} ||
        throw(ArgumentError("adaptive EMPIC multirate checkpoint ledger or charge layout differs"))
    charge = _ams_charge(field.topology, saved.charge)
    append!(arrays, (endpoint.electric, endpoint.magnetic, saved.charge))
    particles = _aep_multirate_checkpoint_populations(saved.particles, model, arrays)
    isequal(charge, _aep_charge(model, particles)) ||
        throw(ArgumentError("adaptive EMPIC multirate checkpoint particle charge differs"))
    e, b = _amv_fields(field, endpoint.electric, endpoint.magnetic)
    energy = _amr_maxwell_energy(field, e, b)
    ledger = saved.ledger
    energy ==
    saved.initial_energy + ledger.splitting + ledger.rounding - ledger.current + mesh_work ||
        throw(ArgumentError("adaptive EMPIC multirate checkpoint cumulative field work differs"))
    if iszero(count)
        (!iszero(base.step) || all(iszero, ledger)) ||
            throw(ArgumentError("unadvanced adaptive EMPIC multirate checkpoint has work history"))
        _yee_check_independent_arrays(arrays)
        return (; particles, opening = nothing)
    end

    latest = saved.latest
    opening_fields =
        reflecting ? (_AEP_MULTIRATE_OPENING_FIELDS..., :wall_intervals) :
        _AEP_MULTIRATE_OPENING_FIELDS
    _validate_checkpoint_container(latest, opening_fields)
    keys(latest) == opening_fields &&
        latest.electric isa Vector{T} &&
        latest.magnetic isa Vector{T} &&
        latest.intervals isa Vector{_AdaptiveYeeMultirateInterval} &&
        length(latest.intervals) == mode.substeps &&
        all(i -> isassigned(latest.intervals, i), eachindex(latest.intervals)) &&
        latest.work isa _AdaptiveMaxwellMultirateWork &&
        latest.ledger isa _AdaptiveYeeMultirateLedger &&
        all(isfinite, latest.ledger) ||
        throw(ArgumentError("adaptive EMPIC multirate checkpoint opening phase differs"))
    append!(arrays, (latest.electric, latest.magnetic, latest.intervals))
    if reflecting
        _aep_multirate_checkpoint_wall_intervals!(model, latest.wall_intervals, arrays)
    end
    opening = _aep_multirate_checkpoint_populations(latest.particles, model, arrays)
    _yee_check_independent_arrays(arrays)
    e0, b0 = _amv_fields(field, latest.electric, latest.magnetic)
    charge0 = _aep_charge(model, opening)
    energy0 = _amr_maxwell_energy(field, e0, b0)
    prior = latest.ledger
    energy0 ==
    saved.initial_energy + prior.splitting + prior.rounding - prior.current + mesh_work &&
        (!iszero(base.step) || count != 1 || all(iszero, prior)) ||
        throw(ArgumentError("adaptive EMPIC multirate checkpoint opening field work differs"))
    replay = _aep_multirate_candidate(
        model,
        opening,
        _aep_copy(opening, T),
        _aep_copy(opening, T),
        similar(model._wall_events, 0),
        e0,
        b0,
        charge0,
        Base.checked_add(base.finest_step, endpoint.step - mode.substeps),
        energy0,
    )
    isequal((endpoint.electric, endpoint.magnetic), (replay.electric, replay.magnetic)) &&
        isequal(charge, replay.charge) &&
        isequal(map(_checkpoint_particle_state, replay.particles), saved.particles) &&
        isequal(latest.intervals, replay.intervals) &&
        isequal(latest.work, replay.work) &&
        isequal(endpoint.last_roundoff_work, replay.work.rounding) &&
        isequal(saved.last_current_work, replay.current_work) &&
        isequal(saved.last_kinetic_change, replay.kinetic_change) || throw(
        ArgumentError("adaptive EMPIC multirate checkpoint macro interval differs from replay"),
    )
    if reflecting
        same = all(eachindex(latest.wall_intervals)) do i
            _aep_multirate_same_wall_interval(latest.wall_intervals[i], replay.wall_intervals[i])
        end
        same || throw(
            ArgumentError("adaptive EMPIC multirate checkpoint wall interval differs from replay"),
        )
    end
    expected_ledger = (
        splitting = prior.splitting + replay.work.splitting,
        rounding = prior.rounding + replay.work.rounding,
        current = prior.current + replay.current_work,
    )
    isequal(ledger, expected_ledger) || throw(
        ArgumentError("adaptive EMPIC multirate checkpoint work increments differ from replay"),
    )
    return (; particles, opening)
end

function _aep_install_multirate_local!(model::AdaptiveYeeEMPIC{T}, saved, validated) where {T}
    mode, sourced = model._multirate, model._sourced
    mode === nothing && throw(ArgumentError("adaptive EMPIC restore requires a multirate clock"))
    field = sourced._field
    _ams_storage(sourced)
    particles = _aep_copy(validated.particles, T)
    candidate = _aep_copy(particles, T)
    latest = if validated.opening === nothing
        nothing
    else
        record = saved.latest
        _AdaptiveYeeMultirateOpening(
            copy(record.electric),
            copy(record.magnetic),
            _aep_copy(validated.opening, T),
            deepcopy(record.intervals),
            deepcopy(record.work),
            deepcopy(record.ledger),
            deepcopy(get(record, :wall_intervals, nothing)),
        )
    end
    events = if latest === nothing || latest.wall_intervals === nothing
        similar(model._wall_events, 0)
    else
        copy(last(latest.wall_intervals).events)
    end
    candidate_events = similar(events, 0)
    endpoint = saved.field
    charge = deepcopy(saved.charge)
    _amv_publish!(
        field,
        endpoint.electric,
        endpoint.magnetic,
        endpoint.time,
        endpoint.step,
        endpoint.last_dt,
        endpoint.last_roundoff_work,
    )
    _ams_publish_charge!(sourced, charge, saved.last_current_work)
    model._particles, model._candidate, model._subcycle_stage = particles, candidate, nothing
    model._wall_events, model._candidate_wall_events = events, candidate_events
    model.last_kinetic_change = saved.last_kinetic_change
    mode.initial_energy = saved.initial_energy
    mode.splitting_work, mode.rounding_work, mode.current_work = saved.ledger
    mode.latest = latest
    return model
end

const _AEP_MULTIRATE_REGRID_POLICY = :dyadic_whitney_empic_hierarchy_and_particle_replay_v1
const _AEP_MULTIRATE_REGRID_FIELDS = (
    :integrator,
    :schema_version,
    :policy,
    :origin,
    :retiming,
    :first_transfer,
    :opening,
    :mesh_work,
    :clock,
    :state,
)

function _aep_multirate_checkpoint(model)
    phase = _aep_multirate_boundary(model)
    state = _aep_multirate_local_snapshot(model)
    history = model._multirate.remesh
    history === nothing && return state
    return (
        integrator = :adaptive_yee_empic,
        schema_version = 25,
        policy = _AEP_MULTIRATE_REGRID_POLICY,
        origin = deepcopy(history.origin),
        retiming = deepcopy(history.entries),
        first_transfer = history.first_transfer,
        opening = deepcopy(history.opening),
        mesh_work = deepcopy(model._mesh_work),
        clock = phase.clock,
        state = state,
    )
end

function _aep_multirate_replay_owner(model, origin, origin_mesh, refinements)
    mesh = CartesianAMRHierarchy(
        origin.nbase,
        origin.lengths,
        refinements;
        periodic = origin.periodic_axes,
    )
    coupling = AdaptiveYeeCoupling(mesh; legacy_numbering = _ayt_legacy_record(origin))
    medium = _amr_maxwell_mesh_medium(origin, origin_mesh, mesh)
    sourced = AdaptiveMaxwellSourced(coupling.topology; c = origin.c, medium...)
    policy = model._multirate
    policy === nothing && throw(ArgumentError("adaptive EMPIC replay requires a multirate policy"))
    mode = _aep_multirate_configuration(sourced, model.particle_boundary, policy.dt, policy.limit)
    mode === nothing && throw(ArgumentError("adaptive EMPIC replay requires a macro duration"))
    return AdaptiveYeeEMPIC(model, coupling, sourced, mode)
end

function _aep_multirate_replay_transfers(
    saved,
    model::AdaptiveYeeEMPIC{T},
    origin,
    mesh,
    arrays,
) where {T}
    entries, start = saved.retiming, saved.first_transfer
    at_start = entries[start].clock
    base = start == 1 ? (time = zero(T), step = 0, finest_step = 0) : entries[start-1].clock
    start == 1 ||
        at_start.step > base.step ||
        throw(ArgumentError("adaptive EMPIC replay must include every consecutive transfer"))
    refinements = start == 1 ? origin.refinements : entries[start-1].refinements
    stage = _aep_multirate_replay_owner(model, origin, mesh, refinements)
    work = sum(
        i -> entries[i].work.stored - entries[i].work.before,
        1:(start-1);
        init = zero(_CompositeQ),
    )
    initial = _aep_validate_multirate_local(saved.opening, stage, base, work, arrays)
    _aep_install_multirate_local!(stage, saved.opening, initial)
    mode, field = stage._multirate, stage._sourced._field
    count = _aep_multirate_macros(mode, field.step, field.last_dt, mode.latest)
    isequal(at_start, _amr_maxwell_segment_clock(base, mode.fast_dt, mode.substeps, count)) ||
        throw(ArgumentError("adaptive EMPIC pre-transfer particle clock differs"))
    for i = start:length(entries)
        entry = entries[i]
        isequal(entry.clock, at_start) ||
            throw(ArgumentError("adaptive EMPIC transfer chain crosses a physical step"))
        target = CartesianAMRHierarchy(
            origin.nbase,
            origin.lengths,
            entry.refinements;
            periodic = origin.periodic_axes,
        )
        old = stage._sourced._field
        fields = _amv_fields(old, old.electric, old.magnetic)
        candidate = _aep_multirate_transfer(stage, target, fields, entry.clock)
        isequal(candidate.entry.work, entry.work) || throw(
            ArgumentError("adaptive EMPIC mesh work differs from particle and field transfer"),
        )
        work += entry.work.stored - entry.work.before
        _aep_multirate_publish_transfer!(stage, candidate, i, work)
    end
    return stage
end

function _aep_validate_multirate_checkpoint(saved, model::AdaptiveYeeEMPIC{T}) where {T}
    mode = model._multirate
    zero_clock = (time = zero(T), step = 0, finest_step = 0)
    arrays = Any[]
    if !(saved isa NamedTuple && haskey(saved, :retiming))
        validated =
            _aep_validate_multirate_local(saved, model, zero_clock, zero(_CompositeQ), arrays)
        return (; owner = model, state = saved, validated)
    end

    _validate_checkpoint_container(saved, _AEP_MULTIRATE_REGRID_FIELDS)
    keys(saved) == _AEP_MULTIRATE_REGRID_FIELDS &&
        saved.integrator === :adaptive_yee_empic &&
        saved.schema_version === 25 &&
        saved.policy === _AEP_MULTIRATE_REGRID_POLICY &&
        saved.clock isa _AdaptiveMaxwellMacroClock{T} &&
        saved.mesh_work isa _CompositeQ &&
        isfinite(saved.mesh_work) &&
        saved.retiming isa Vector{_AdaptiveMaxwellRetiming{T}} &&
        all(i -> isassigned(saved.retiming, i), eachindex(saved.retiming)) &&
        saved.first_transfer isa Int &&
        1 <= saved.first_transfer <= length(saved.retiming) ||
        throw(ArgumentError("adaptive EMPIC multirate hierarchy checkpoint layout differs"))
    origin =
        mode.remesh === nothing ? _amr_maxwell_origin(model._sourced._field, model.coupling.mesh) :
        mode.remesh.origin
    _ayt_check_numbering(saved.origin, model.coupling.topology)
    typeof(saved.origin) === typeof(origin) && isequal(saved.origin, origin) ||
        throw(ArgumentError("adaptive EMPIC multirate origin mesh or material differs"))
    mesh = CartesianAMRHierarchy(
        origin.nbase,
        origin.lengths,
        origin.refinements;
        periodic = origin.periodic_axes,
    )
    timeline = _amr_maxwell_checkpoint_timeline(origin, mesh, saved.retiming, mode.dt, mode.limit)
    timeline.work == saved.mesh_work ||
        throw(ArgumentError("adaptive EMPIC multirate cumulative mesh work differs"))
    stage = _aep_multirate_replay_transfers(saved, model, origin, mesh, arrays)
    state = saved.state
    validated = _aep_validate_multirate_local(state, stage, timeline.clock, timeline.work, arrays)
    active, endpoint = stage._multirate, state.field
    count = _aep_multirate_macros(active, endpoint.step, endpoint.last_dt, state.latest)
    clock = _amr_maxwell_segment_clock(timeline.clock, active.fast_dt, active.substeps, count)
    first_entry = first(saved.retiming)
    isequal(saved.clock, clock) &&
        state.initial_energy == saved.opening.initial_energy &&
        (!iszero(first_entry.clock.step) || first_entry.work.before == state.initial_energy) ||
        throw(ArgumentError("adaptive EMPIC multirate global time or initial energy differs"))
    # Regridding cannot introduce, delete or reorder particles. If the
    # transferred phase is still present, compare its complete state too.
    before = saved.opening.particles
    length(state.particles) == length(before) ||
        throw(ArgumentError("adaptive EMPIC multirate population count changed at transfer"))
    for (a, b) in zip(state.particles, before)
        isequal((a.q, a.m, a.weight, a.id, a.tag), (b.q, b.m, b.weight, b.id, b.tag)) ||
            throw(ArgumentError("adaptive EMPIC multirate particle inventory changed at transfer"))
    end
    if count <= 1
        local_phase = iszero(count) ? endpoint : state.latest
        records = iszero(count) ? state.particles : state.latest.particles
        ledger = iszero(count) ? state.ledger : state.latest.ledger
        field = stage._sourced._field
        isequal(local_phase.electric, field.electric) &&
            isequal(local_phase.magnetic, field.magnetic) &&
            isequal(records, before) &&
            isequal(ledger, saved.opening.ledger) ||
            throw(ArgumentError("adaptive EMPIC post-transfer fields, particles or work differ"))
    end
    active.remesh = _AdaptiveYeeMultirateRemesh(
        deepcopy(origin),
        deepcopy(saved.retiming),
        saved.first_transfer,
        deepcopy(saved.opening),
    )
    return (; owner = stage, state, validated)
end

function _aep_restore_multirate!(model::AdaptiveYeeEMPIC, saved)
    _ams_storage(model._sourced)
    incoming = _aep_validate_multirate_checkpoint(saved, model)
    stage = _aep_install_multirate_local!(incoming.owner, incoming.state, incoming.validated)
    if stage === model
        model._multirate.remesh = nothing
        model._regrid_count, model._mesh_work, model._last_regrid = 0, zero(_CompositeQ), nothing
        return model
    end
    model.coupling, model._sourced, model._background =
        stage.coupling, stage._sourced, stage._background
    model._multirate = stage._multirate
    model._particles, model._candidate, model._subcycle_stage =
        stage._particles, stage._candidate, nothing
    model._wall_events, model._candidate_wall_events =
        stage._wall_events, stage._candidate_wall_events
    model.last_kinetic_change = stage.last_kinetic_change
    model._regrid_count, model._mesh_work, model._last_regrid =
        stage._regrid_count, stage._mesh_work, stage._last_regrid
    return model
end
