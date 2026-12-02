const _IONIZING_ES_CHECKPOINT_KEYS = (
    :integrator,
    :schema_version,
    :source_policy,
    :inner,
    :runtime,
    :rng,
    :initial_neutral,
    :cross_section,
    :E_iz,
    :time,
    :step,
    :initial_counts,
    :initial_nextid,
    :nextid,
    :last,
    :total,
)
const _MOVING_IONIZING_ES_CHECKPOINT_KEYS = (_IONIZING_ES_CHECKPOINT_KEYS..., :neutral_velocity)

function _checkpoint_state(st::IonizingElectrostaticPIC, species::AbstractVector)
    _ionizing_es_validate_binding(st, species)
    _ionizing_es_boundary(st)
    moving = _ionizing_es_moving(st)
    state = (
        integrator = :ionizing_espic,
        schema_version = moving ? 2 : 1,
        source_policy = moving ? :moving_cold_post_drift_backprime : :cold_post_drift_backprime,
        inner = _checkpoint_state(st.inner, st.species),
        runtime = _collisional_runtime(),
        rng = deepcopy(st.rng),
        initial_neutral = st.initial_neutral,
        cross_section = st.cross_section,
        E_iz = st.E_iz,
        time = st.time,
        step = st.step,
        initial_counts = st.initial_counts,
        initial_nextid = st.initial_nextid,
        nextid = st.nextid,
        last = st.last,
        total = st.total,
    )
    return moving ? merge(state, (neutral_velocity = st.neutral_velocity,)) : state
end

function _validate_ionizing_es_exchange(exchange, st::IonizingElectrostaticPIC)
    exchange isa _IonizingESExchange || throw(ArgumentError("invalid ionization receipt types"))
    x = exchange
    all(q -> denominator(q) > 0, (
        x.neutral, x.binding, x.kinetic_loss, x.birth_phase_energy, x.field_rounding,
        x.recoil..., x.birth_phase_momentum...,
    )) && x.events >= 0 && x.neutral >= 0 && x.kinetic_loss >= 0 &&
        x.birth_phase_energy >= -_ionizing_es_bulk(st, x.neutral).energy &&
        x.binding == _exact_rational(st.E_iz) * x.neutral ||
        throw(ArgumentError("invalid represented ionization exchange"))
    if iszero(x.events)
        x == _zero_ionizing_es_exchange() ||
            throw(ArgumentError("a zero-event ionization receipt must be empty"))
    else
        x.neutral > 0 || throw(ArgumentError("ionization events require positive neutral debit"))
    end
    return nothing
end

function _validate_checkpoint_state(s, st::IonizingElectrostaticPIC{D,T}) where {D,T}
    moving = _ionizing_es_moving(st)
    expected = moving ? _MOVING_IONIZING_ES_CHECKPOINT_KEYS : _IONIZING_ES_CHECKPOINT_KEYS
    _validate_checkpoint_container(s, expected)
    keys(s) == expected &&
        s.integrator === :ionizing_espic &&
        s.schema_version === (moving ? 2 : 1) &&
        s.source_policy === (moving ? :moving_cold_post_drift_backprime : :cold_post_drift_backprime) ||
        throw(ArgumentError("unsupported ionizing ES checkpoint schema or birth phase"))
    if moving
        s.neutral_velocity isa NTuple{3,T} && isequal(s.neutral_velocity, st.neutral_velocity) ||
            throw(ArgumentError("ionizing ES checkpoint neutral velocity differs"))
    end
    isequal(s.runtime, _collisional_runtime()) && s.rng isa Random.Xoshiro ||
        throw(ArgumentError("ionizing ES checkpoint requires its Xoshiro runtime and platform"))
    _validate_collisional_rng(s.rng)
    _validate_checkpoint_configuration(
        (inner = s.inner, species = st.species, rng = st.rng, candidate_rng = st.candidate_rng),
        st.inner,
        (s.rng,),
    )
    s.initial_neutral isa _IonizingESQ && s.cross_section isa T && s.E_iz isa T &&
        isequal((s.initial_neutral, s.cross_section, s.E_iz),
                (st.initial_neutral, st.cross_section, st.E_iz)) ||
        throw(ArgumentError("ionizing ES checkpoint source configuration differs"))
    _validate_checkpoint_state(s.inner, st.inner)
    s.time isa T && s.step isa Int && s.inner.initialized === true ||
        throw(ArgumentError("ionizing ES checkpoint must be an initialized completed boundary"))
    _validate_ionizing_es_clock(s.time, s.step, s.inner.primed, s.inner.last_dt)
    _validate_ionizing_es_exchange(s.last, st)
    _validate_ionizing_es_exchange(s.total, st)
    s.last.events <= s.total.events &&
        s.last.neutral <= s.total.neutral <= st.initial_neutral &&
        s.last.kinetic_loss <= s.total.kinetic_loss &&
        s.total.birth_phase_energy - s.last.birth_phase_energy >=
        -_ionizing_es_bulk(st, s.total.neutral - s.last.neutral).energy &&
        (s.step != 0 || iszero(s.total.events)) ||
        throw(ArgumentError("ionizing ES source exchanges disagree with its history"))
    s.initial_counts isa NTuple{2,Int} &&
        s.initial_nextid isa UInt64 && s.nextid isa UInt64 ||
        throw(ArgumentError("ionizing ES checkpoint id metadata differs"))
    length(s.inner.species) == 2 ||
        throw(ArgumentError("ionizing ES checkpoint requires both populations"))
    e, i = s.inner.species
    for (k, p) in enumerate((e, i))
        isequal((p.q, p.m), st.factors[k]) &&
            all(a -> a isa Vector, (p.x..., p.v..., p.weight, p.id, p.tag)) &&
            all(w -> isfinite(w) && w > 0, p.weight) ||
            throw(ArgumentError("saved ionizing ES particles differ from the fixed configuration"))
    end
    iszero(_espic_charges(st.inner, s.inner.species).net) ||
        throw(ArgumentError("saved ionizing ES charge must be exactly neutral"))
    _ionizing_es_history(
        e, i, s.initial_counts, s.initial_nextid, s.nextid, s.total.events, s.total.neutral,
    )
    fields = (s.inner.E..., s.inner.ne)
    for (a, field) in enumerate(fields)
        field isa Array{T,D} || throw(ArgumentError("ionizing ES requires ordinary saved fields"))
        any(b -> _particle_arrays_mightalias(field, fields[b]), 1:(a-1)) &&
            throw(ArgumentError("ionizing ES saved fields must be independent"))
    end
    last_e = length(e.weight)-s.last.events+1:length(e.weight)
    last_i = length(i.weight)-s.last.events+1:length(i.weight)
    for (p, q) in zip(last_e, last_i), d = 1:D
        isequal(e.x[d][p], i.x[d][q]) ||
            throw(ArgumentError("ionizing ES last birth pairs must retain their co-location"))
    end
    _exact_float_sum(view(e.weight, last_e)) == s.last.neutral ||
        throw(ArgumentError("ionizing ES last neutral debit differs from saved birth weights"))
    if s.last.events > 0
        newborns = (
            _ionizing_es_birth_tail(_checkpoint_species(e, Val(D), T), first(last_e) - 1),
            _ionizing_es_birth_tail(_checkpoint_species(i, Val(D), T), first(last_i) - 1),
        )
        _validate_ionizing_es_birth_phase(
            st.inner.g, s.inner.E, s.inner.last_dt, newborns, st.neutral_velocity,
        )
        phase = _ionizing_es_birth_phase(st, newborns, s.last.neutral)
        phase.energy == s.last.birth_phase_energy && phase.momentum == s.last.birth_phase_momentum ||
            throw(ArgumentError("ionizing ES last newborn phase receipt differs from saved rows"))
    end
    return nothing
end

function _validate_ionizing_es_birth_phase(
    g::FourierGrid{D,T},
    E,
    dt,
    newborns,
    drift = ntuple(_ -> zero(T), 3),
) where {D,T}
    count = nparticles(first(newborns))
    sampled = ntuple(_ -> Vector{T}(undef, count), 3)
    velocity = ntuple(_ -> Vector{T}(undef, count), 3)
    for ps in newborns
        foreach(fill!, velocity, drift)
        expected = ParticleSet{D,T}(ps.x, velocity, ps.weight, ps.id, ps.tag, ps.q, ps.m)
        _prime_ionizing_es_births!(sampled, E, g, expected, dt)
        isequal(expected.v, ps.v) ||
            throw(ArgumentError("ionizing ES newborn velocity differs from the carried half step"))
    end
    return nothing
end

function _restore_checkpoint_state!(st::IonizingElectrostaticPIC, species::AbstractVector, s)
    _ionizing_es_validate_binding(st, species; values = false)
    _validate_checkpoint_state(s, st)
    saved = deepcopy(s)
    # The canonical ES collection loader validates and reserves both destination
    # populations, then copies the carried fields, phase and particles verbatim.
    _restore_checkpoint_state!(st.inner, st.species, saved.inner)
    copy!(st.rng, saved.rng)
    st.time, st.step = saved.time, saved.step
    st.initial_counts = saved.initial_counts
    st.initial_nextid, st.nextid = saved.initial_nextid, saved.nextid
    st.last, st.total = saved.last, saved.total
    st.initialized = true
    return st
end

function save_checkpoint(path::AbstractString, st::IonizingElectrostaticPIC, species::AbstractVector)
    _ionizing_es_acquire!(st)
    try
        return _save_checkpoint(path, st, _checkpoint_state(st, species))
    finally
        st.busy[] = false
    end
end

function load_checkpoint!(
    st::IonizingElectrostaticPIC,
    species::AbstractVector,
    path::AbstractString,
)
    _ionizing_es_acquire!(st)
    try
        return _restore_checkpoint_state!(st, species, deserialize(path))
    finally
        st.busy[] = false
    end
end

function archive_run(
    path::AbstractString,
    st::IonizingElectrostaticPIC,
    species::AbstractVector;
    kwargs...,
)
    _ionizing_es_acquire!(st)
    try
        return _archive_run(path, st, _checkpoint_state(st, species); kwargs...)
    finally
        st.busy[] = false
    end
end

function load_archive!(st::IonizingElectrostaticPIC, species::AbstractVector, path::AbstractString)
    _ionizing_es_acquire!(st)
    try
        return _restore_checkpoint_state!(st, species, load_run(path).state)
    finally
        st.busy[] = false
    end
end
