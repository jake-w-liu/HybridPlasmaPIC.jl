const _AEP_MULTIRATE_POLICY = :yee_whitney_particle_dyadic_maxwell_interval_currents_v1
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
const _AEP_MULTIRATE_OPENING_FIELDS = (
    :electric, :magnetic, :particles, :intervals, :work, :ledger,
)

_aep_multirate_wire_configuration(mode) =
    (dt = mode.dt, fast_dt = mode.fast_dt, level_intervals = _aep_multirate_layout(mode))

function _aep_multirate_checkpoint(model)
    _aep_multirate_boundary(model)
    sourced, mode = model._sourced, model._multirate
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
    return (
        integrator = :adaptive_yee_empic,
        schema_version = 20,
        policy = _AEP_MULTIRATE_POLICY,
        configuration = _aep_multirate_wire_configuration(mode),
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

function _aep_multirate_checkpoint_populations(records, model::AdaptiveYeeEMPIC{T}, arrays) where {T}
    records isa Vector && all(i -> isassigned(records, i), eachindex(records)) ||
        throw(ArgumentError("adaptive EMPIC multirate checkpoint requires an ordered particle vector"))
    particles = _ElectrostaticHostParticle{3,T}[]
    for record in records
        _validate_checkpoint_container(record, _CHECKPOINT_PARTICLE_FIELDS)
        keys(record) == _CHECKPOINT_PARTICLE_FIELDS ||
            throw(ArgumentError("adaptive EMPIC multirate checkpoint particle keys differ"))
        ps = _checkpoint_species(record, Val(3), T)
        ps isa _ElectrostaticHostParticle{3,T} ||
            throw(ArgumentError("adaptive EMPIC multirate checkpoint requires ordinary particle vectors"))
        push!(particles, ps)
        append!(arrays, _aep_arrays(ps))
    end
    _aep_validate_particles(model.coupling, particles)
    return particles
end

function _aep_validate_multirate_checkpoint(saved, model::AdaptiveYeeEMPIC{T}) where {T}
    mode, field = model._multirate, model._sourced._field
    expected = _aep_multirate_wire_configuration(mode)
    _validate_checkpoint_container(saved, _AEP_MULTIRATE_FIELDS)
    keys(saved) == _AEP_MULTIRATE_FIELDS &&
        saved.integrator === :adaptive_yee_empic &&
        saved.schema_version === 20 &&
        saved.policy === _AEP_MULTIRATE_POLICY &&
        typeof(saved.configuration) === typeof(expected) && isequal(saved.configuration, expected) &&
        saved.background_density isa _CompositeQ &&
        isequal(saved.background_density, model.background_density) ||
        throw(ArgumentError("adaptive EMPIC multirate checkpoint configuration differs"))
    endpoint = saved.field
    _validate_checkpoint_state(endpoint, field)
    count = _aep_multirate_macros(mode, endpoint.step, endpoint.last_dt, saved.latest)
    _ams_work(endpoint.step, saved.last_current_work)
    _aep_kinetic_phase(endpoint.step, saved.last_kinetic_change)
    saved.initial_energy isa _CompositeQ && isfinite(saved.initial_energy) &&
        saved.initial_energy >= 0 &&
        saved.ledger isa _AdaptiveYeeMultirateLedger && all(isfinite, saved.ledger) &&
        saved.charge isa Vector{_CompositeQ} ||
        throw(ArgumentError("adaptive EMPIC multirate checkpoint ledger or charge layout differs"))
    charge = _ams_charge(field.topology, saved.charge)
    arrays = Any[endpoint.electric, endpoint.magnetic, saved.charge]
    particles = _aep_multirate_checkpoint_populations(saved.particles, model, arrays)
    isequal(charge, _aep_charge(model, particles)) ||
        throw(ArgumentError("adaptive EMPIC multirate checkpoint particle charge differs"))
    e, b = _amv_fields(field, endpoint.electric, endpoint.magnetic)
    energy = _amr_maxwell_energy(field, e, b)
    ledger = saved.ledger
    energy == saved.initial_energy + ledger.splitting + ledger.rounding - ledger.current ||
        throw(ArgumentError("adaptive EMPIC multirate checkpoint cumulative field work differs"))
    if iszero(count)
        all(iszero, ledger) ||
            throw(ArgumentError("unadvanced adaptive EMPIC multirate checkpoint has work history"))
        _yee_check_independent_arrays(arrays)
        return (; particles, opening = nothing)
    end

    latest = saved.latest
    _validate_checkpoint_container(latest, _AEP_MULTIRATE_OPENING_FIELDS)
    keys(latest) == _AEP_MULTIRATE_OPENING_FIELDS &&
        latest.electric isa Vector{T} && latest.magnetic isa Vector{T} &&
        latest.intervals isa Vector{_AdaptiveYeeMultirateInterval} &&
        length(latest.intervals) == mode.substeps &&
        all(i -> isassigned(latest.intervals, i), eachindex(latest.intervals)) &&
        latest.work isa _AdaptiveMaxwellMultirateWork &&
        latest.ledger isa _AdaptiveYeeMultirateLedger && all(isfinite, latest.ledger) ||
        throw(ArgumentError("adaptive EMPIC multirate checkpoint opening phase differs"))
    append!(arrays, (latest.electric, latest.magnetic, latest.intervals))
    opening = _aep_multirate_checkpoint_populations(latest.particles, model, arrays)
    _yee_check_independent_arrays(arrays)
    e0, b0 = _amv_fields(field, latest.electric, latest.magnetic)
    charge0 = _aep_charge(model, opening)
    energy0 = _amr_maxwell_energy(field, e0, b0)
    prior = latest.ledger
    energy0 == saved.initial_energy + prior.splitting + prior.rounding - prior.current &&
        (count != 1 || all(iszero, prior)) ||
        throw(ArgumentError("adaptive EMPIC multirate checkpoint opening field work differs"))
    replay = _aep_multirate_candidate(
        model, opening, _aep_copy(opening, T), _aep_copy(opening, T), _AdaptiveYeeWallEvent{T}[],
        e0, b0, charge0, endpoint.step - mode.substeps, energy0,
    )
    isequal((endpoint.electric, endpoint.magnetic), (replay.electric, replay.magnetic)) &&
        isequal(charge, replay.charge) &&
        isequal(map(_checkpoint_particle_state, replay.particles), saved.particles) &&
        isequal(latest.intervals, replay.intervals) && isequal(latest.work, replay.work) &&
        isequal(endpoint.last_roundoff_work, replay.work.rounding) &&
        isequal(saved.last_current_work, replay.current_work) &&
        isequal(saved.last_kinetic_change, replay.kinetic_change) ||
        throw(ArgumentError("adaptive EMPIC multirate checkpoint macro interval differs from replay"))
    expected_ledger = (
        splitting = prior.splitting + replay.work.splitting,
        rounding = prior.rounding + replay.work.rounding,
        current = prior.current + replay.current_work,
    )
    isequal(ledger, expected_ledger) ||
        throw(ArgumentError("adaptive EMPIC multirate checkpoint work increments differ from replay"))
    return (; particles, opening)
end

function _aep_restore_multirate!(model::AdaptiveYeeEMPIC{T}, saved) where {T}
    mode, sourced = model._multirate, model._sourced
    field = sourced._field
    _ams_storage(sourced)
    validated = _aep_validate_multirate_checkpoint(saved, model)
    particles = _aep_copy(validated.particles, T)
    candidate = _aep_copy(particles, T)
    latest = if validated.opening === nothing
        nothing
    else
        record = saved.latest
        _AdaptiveYeeMultirateOpening(
            copy(record.electric), copy(record.magnetic), _aep_copy(validated.opening, T),
            deepcopy(record.intervals), deepcopy(record.work), deepcopy(record.ledger),
        )
    end
    endpoint = saved.field
    charge = deepcopy(saved.charge)
    _amv_publish!(
        field, endpoint.electric, endpoint.magnetic, endpoint.time, endpoint.step, endpoint.last_dt,
        endpoint.last_roundoff_work,
    )
    _ams_publish_charge!(sourced, charge, saved.last_current_work)
    model._particles, model._candidate, model._subcycle_stage = particles, candidate, nothing
    model.last_kinetic_change = saved.last_kinetic_change
    mode.initial_energy = saved.initial_energy
    mode.splitting_work, mode.rounding_work, mode.current_work = saved.ledger
    mode.latest = latest
    return model
end
