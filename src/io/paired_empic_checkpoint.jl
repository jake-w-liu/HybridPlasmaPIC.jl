const _PAIRED_EMPIC_CHECKPOINT_FIELDS =
    (:integrator, :schema, :phase, :configuration, :born, :last_birth, :inner)

function _paired_empic_configuration(st)
    return (
        pair_rate = st.pair_rate,
        pair_capacity = st.pair_capacity,
        pair_weight = st.pair_weight,
        velocity = st.velocity,
        seed = st.seed,
        birth_limit = st.birth_limit,
        birth_tag = st.birth_tag,
        id_namespace = st.id_namespace,
        id_origin = st.id_origin,
        qm = st.qm,
        initial_counts = map(ps -> length(ps.id), st.initial),
        placement = :philox_pair_id_cartesian,
        deposition = :signed_stencil_total_before_rounding,
        source_clock = :accepted_represented_public_time,
    )
end

function _checkpoint_state(st::PairedEMPICStepper, species::AbstractVector)
    _paired_empic_binding(st, species)
    st.initialized || throw(ArgumentError("initialize paired EMPIC before saving"))
    return (
        integrator = :paired_empic,
        schema = 1,
        phase = :integer_positions_previous_fast_half_velocities,
        configuration = _paired_empic_configuration(st),
        born = st.born,
        last_birth = deepcopy(st.last_birth),
        inner = _checkpoint_state(st.inner, st.species),
    )
end

function _paired_empic_report_values(report)
    return (
        report.opening_time,
        report.born,
        report.carried_energy_change,
        report.carried_momentum_change,
    )
end

function _paired_empic_checkpoint_clock(st, inner, born, report)
    opened = report.opening_time
    isfinite(opened) && 0 <= opened <= inner.time && born == _paired_empic_due(st, inner.time) ||
        throw(ArgumentError("paired EMPIC checkpoint clock or accepted birth count differs"))
    if inner.step == 0
        iszero(opened) && iszero(inner.time) && iszero(born) ||
            throw(ArgumentError("paired EMPIC initial phase cannot contain births"))
        return 0
    end
    fast = _require_resolved_dt("paired EMPIC checkpoint fast interval", inner.last_sub_dt)
    _require_resolved_dt("paired EMPIC checkpoint macro interval", inner.last_dt)
    opened < inner.time &&
        (inner.step == 1 ? iszero(opened) : opened > 0) &&
        isequal(fast, inner.last_dt / inner.n_sub) &&
        isequal(
            _validated_step_clock(opened, inner.step - 1, fast, inner.n_sub),
            (inner.time, inner.step),
        ) || throw(ArgumentError("paired EMPIC checkpoint latest fast-clock transition differs"))
    return _paired_empic_due(st, opened)
end

function _paired_empic_replay(st, data, populations, opened)
    inner = data.inner
    es, work = st.inner, st.work
    stage = work.stage
    fields = deepcopy(inner.fields)
    _restore_checkpoint_fields!(_empic_checkpoint_fields(stage), fields)
    charges = _pic_collection_charges(es.g, es.n0, populations)
    target = _empic_collection_charge_target(es, _empic_collection(es), charges)
    _paired_empic_charge!(stage.rho_n, work.charge, stage, populations, target)
    isequal(stage.rho_n, fields.rho_np1) ||
        throw(ArgumentError("paired EMPIC checkpoint endpoint density differs from replay"))
    if inner.step == 0
        isequal(fields.rho_n, fields.rho_np1) && all(a -> all(iszero, a), fields.J) ||
            throw(ArgumentError("paired EMPIC initial checkpoint contains interval history"))
    end

    reported = data.last_birth
    count = data.born - opened
    if !iszero(count)
        _paired_empic_fill_births!(st, opened, data.born)
    end
    actual = _paired_empic_prime_births!(st, stage, inner.last_sub_dt, reported.opening_time, count)
    isequal(_paired_empic_report_values(actual), _paired_empic_report_values(reported)) ||
        throw(ArgumentError("paired EMPIC checkpoint birth transfer differs from replay"))
    if !iszero(count)
        for (ps, newborn) in zip(populations, st.new_rows)
            tail = (nparticles(ps)-count+1):nparticles(ps)
            for (saved, replay) in zip(_paired_empic_arrays(ps), _paired_empic_arrays(newborn))
                all(i -> isequal(saved[tail[i]], replay[i]), eachindex(replay)) ||
                    throw(ArgumentError("paired EMPIC checkpoint newborn differs from replay"))
            end
        end
    end
    return nothing
end

function _validate_checkpoint_state(s, st::PairedEMPICStepper{D,T}) where {D,T}
    s isa NamedTuple &&
        keys(s) === _PAIRED_EMPIC_CHECKPOINT_FIELDS &&
        s.integrator === :paired_empic &&
        s.schema === 1 &&
        s.phase === :integer_positions_previous_fast_half_velocities ||
        throw(ArgumentError("unsupported paired EMPIC checkpoint family/schema/phase"))
    config = _paired_empic_configuration(st)
    typeof(s.configuration) === typeof(config) && isequal(s.configuration, config) ||
        throw(ArgumentError("paired EMPIC checkpoint source configuration differs"))
    s.born isa Int &&
        0 <= s.born <= st.pair_capacity &&
        s.last_birth isa _PairedEMPICBirthReport{T} ||
        throw(ArgumentError("paired EMPIC checkpoint birth receipt or count differs"))
    es = st.inner
    inner = s.inner
    inner isa NamedTuple && keys(inner) === _EMPIC_COLLECTION_CHECKPOINT_FIELDS ||
        throw(ArgumentError("paired EMPIC checkpoint requires native synchronous EMPIC state"))
    inner.initialized === true &&
        inner.relativistic === false &&
        inner.c === st.fields_policy.c &&
        inner.n_sub === st.fields_policy.n_sub ||
        throw(ArgumentError("paired EMPIC checkpoint numerical configuration differs"))
    populations = _validate_empic_collection_checkpoint_envelope(inner, es, es.g, 1)
    length(populations) == 2 ||
        throw(ArgumentError("paired EMPIC checkpoint requires two populations"))
    _paired_empic_inventory(st, populations, s.born)
    opened = _paired_empic_checkpoint_clock(st, inner, s.born, s.last_birth)
    s.last_birth.born == s.born - opened <= st.birth_limit ||
        throw(ArgumentError("paired EMPIC checkpoint batch exceeds its birth limit"))
    # Check source aliases before using private replay buffers.
    fields = _empic_collection_checkpoint_arrays(es, inner.fields)
    for ps in populations, newborn in st.new_rows
        !_particle_sets_mightalias(ps, newborn) ||
            throw(ArgumentError("paired EMPIC checkpoint particles alias newborn scratch"))
    end
    for a in fields, b in _paired_empic_checkpoint_scratch(st)
        !Base.mightalias(a, b) ||
            throw(ArgumentError("paired EMPIC checkpoint fields alias private replay storage"))
    end
    _paired_empic_replay(st, s, populations, opened)
    return nothing
end

function _paired_empic_checkpoint_scratch(st)
    stage, g = st.work.stage, st.inner.g
    return (
        _empic_transaction_fields(stage)...,
        _empic_electron_gathers(stage)...,
        _empic_ion_gathers(stage)...,
        st.work.charge,
        g.cbuf,
        g.abuf,
        g.tbuf,
        g.sbuf,
        _paired_empic_arrays(st.new_rows[1])...,
        _paired_empic_arrays(st.new_rows[2])...,
    )
end

function _restore_checkpoint_state!(st::PairedEMPICStepper, species::AbstractVector, s)
    _paired_empic_binding(st, species; values = false)
    _validate_checkpoint_state(s, st)
    report = deepcopy(s.last_birth)
    _restore_checkpoint_state!(st.inner, st.species, s.inner)
    st.clock = _paired_empic_clock(st.inner)
    st.born = s.born
    st.last_birth = report
    st.initialized = true
    return st
end

function save_checkpoint(
    path::AbstractString,
    st::PairedEMPICStepper,
    species::AbstractVector = st.species,
)
    _paired_empic_acquire!(st)
    try
        return _save_checkpoint(path, st, _checkpoint_state(st, species))
    finally
        st.busy[] = false
    end
end

function load_checkpoint!(st::PairedEMPICStepper, species::AbstractVector, path::AbstractString)
    _paired_empic_acquire!(st)
    try
        return _restore_checkpoint_state!(st, species, deserialize(path))
    finally
        st.busy[] = false
    end
end
load_checkpoint!(st::PairedEMPICStepper, path::AbstractString) =
    load_checkpoint!(st, st.species, path)

function archive_run(
    path::AbstractString,
    st::PairedEMPICStepper,
    species::AbstractVector = st.species;
    kwargs...,
)
    _paired_empic_acquire!(st)
    try
        return _archive_run(path, st, _checkpoint_state(st, species); kwargs...)
    finally
        st.busy[] = false
    end
end

function load_archive!(st::PairedEMPICStepper, species::AbstractVector, path::AbstractString)
    _paired_empic_acquire!(st)
    try
        return _restore_checkpoint_state!(st, species, load_run(path).state)
    finally
        st.busy[] = false
    end
end
load_archive!(st::PairedEMPICStepper, path::AbstractString) = load_archive!(st, st.species, path)
