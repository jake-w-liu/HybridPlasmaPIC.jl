const _ANTENNA_HYBRID_CHECKPOINT_KEYS = (
    :integrator,
    :schema_version,
    :source_policy,
    :inner,
    :fields,
    :floor_count,
    :profile,
    :source_clock,
    :work,
)

const _TIMED_ANTENNA_HYBRID_CHECKPOINT_KEYS =
    (_ANTENNA_HYBRID_CHECKPOINT_KEYS..., :envelope, :source_time_before)

_antenna_envelope_record(e::_AntennaLinearEnvelope) = (times = e.times, gains = e.gains)

function _antenna_reservoir_record(r::_AntennaReservoir)
    record = (
        initial_energy = r.initial_energy,
        initial_polarity = r.initial_polarity,
        curl = r.curl,
        before = r.last === nothing ? nothing : r.before,
        last = r.last,
    )
    return _antenna_powered(r.supply_power) ?
           (; record..., supply_power = _antenna_power_record(r.supply_power)) : record
end

function _antenna_checkpoint_keys(st::AntennaHybridStepper)
    if st._envelope !== nothing
        base = _TIMED_ANTENNA_HYBRID_CHECKPOINT_KEYS
    elseif st._reservoir !== nothing
        base = (_ANTENNA_HYBRID_CHECKPOINT_KEYS..., :source_time_before)
    else
        base = _ANTENNA_HYBRID_CHECKPOINT_KEYS
    end
    return st._reservoir === nothing ? base : (base..., :reservoir)
end

function _antenna_checkpoint_policy(st::AntennaHybridStepper)
    reservoir = st._reservoir
    if reservoir !== nothing
        power = reservoir.supply_power
        if power isa _AntennaPowerSchedule
            return _antenna_hybrid_transport(st) ?
                   (10, :post_transport_field_scheduled_reservoir_midpoint) :
                   (9, :post_field_scheduled_reservoir_midpoint)
        elseif _antenna_powered(power)
            return _antenna_hybrid_transport(st) ?
                   (8, :post_transport_field_powered_reservoir_midpoint) :
                   (7, :post_field_powered_reservoir_midpoint)
        end
        return _antenna_hybrid_transport(st) ?
               (6, :post_transport_field_reciprocal_reservoir_midpoint) :
               (5, :post_field_reciprocal_reservoir_midpoint)
    end
    timed = st._envelope !== nothing
    if _antenna_hybrid_transport(st)
        return timed ? (4, :post_transport_field_envelope_work) :
               (3, :post_transport_field_magnetic_work)
    end
    return timed ? (2, :post_field_envelope_work) : (1, :post_field_magnetic_work)
end

function _checkpoint_state(
    st::AntennaHybridStepper{D,T},
    particles::_HybridPopulations{D,T},
) where {D,T}
    work = _antenna_hybrid_work(st)
    _antenna_hybrid_storage(st, particles)
    pulse = st._envelope
    schema, policy = _antenna_checkpoint_policy(st)
    saved = (
        integrator = :antenna_hybrid,
        schema_version = schema,
        source_policy = policy,
        inner = _checkpoint_state(st.inner, particles),
        fields = _hybrid_field_state(st.inner.fields),
        floor_count = st.inner.fields.floor_count[],
        profile = st._profile,
        source_clock = st._source_clock[],
        work = work,
    )
    pulse === nothing || (saved = merge(saved, (envelope = _antenna_envelope_record(pulse),)))
    reservoir = st._reservoir
    if pulse !== nothing || reservoir !== nothing
        saved = merge(saved, (source_time_before = st._source_time_before[],))
    end
    return reservoir === nothing ? saved :
           merge(saved, (reservoir = _antenna_reservoir_record(reservoir),))
end

function _validate_antenna_reservoir_checkpoint(
    @nospecialize(s),
    st,
    reservoir::_AntennaReservoir{D,T},
) where {D,T}
    record = s.reservoir
    powered = _antenna_powered(reservoir.supply_power)
    base = (:initial_energy, :initial_polarity, :curl, :before, :last)
    expected = powered ? (base..., :supply_power) : base
    _validate_checkpoint_container(record, expected)
    keys(record) == expected &&
        record.initial_energy isa _AntennaWorkQ &&
        record.initial_energy == reservoir.initial_energy &&
        record.initial_polarity === reservoir.initial_polarity &&
        record.curl isa NTuple{3,Array{T,D}} &&
        isequal(record.curl, reservoir.curl) ||
        throw(ArgumentError("antenna checkpoint reservoir configuration or stored curl differs"))

    if powered
        power = _antenna_power_record(reservoir.supply_power)
        typeof(record.supply_power) === typeof(power) && isequal(record.supply_power, power) ||
            throw(ArgumentError("antenna checkpoint reservoir supply power differs"))
    end
    opening_supply = _antenna_reservoir_supplied(reservoir, s.source_time_before)
    closing_supply = _antenna_reservoir_supplied(reservoir, first(s.source_clock))
    opening = reservoir.initial_energy + opening_supply - s.work.previous
    energy = reservoir.initial_energy + closing_supply - s.work.previous
    opening >= 0 && energy >= 0 && reservoir.initial_energy + closing_supply >= s.work.total ||
        throw(ArgumentError("antenna checkpoint reservoir energy is negative"))
    if s.inner.step == 0 || !st._active
        record.before === nothing && record.last === nothing ||
            throw(ArgumentError("inactive antenna checkpoint reservoir must have empty history"))
        return nothing
    end
    record.before isa NTuple{3,Array{T,D}} &&
        all(a -> size(a) == st.inner.g.n && all(isfinite, a), record.before) ||
        throw(ArgumentError("antenna checkpoint reservoir requires finite pre-source fields"))
    receipt = record.last
    receipt isa _AntennaReservoirReceipt &&
        (receipt.polarity_before == 1 || receipt.polarity_before == -1) &&
        (s.inner.step > 1 || receipt.polarity_before === reservoir.initial_polarity) ||
        throw(ArgumentError("antenna checkpoint reservoir source phase differs"))
    before = _antenna_magnetic_energy(record.before, st.inner.g)
    before == s.work.energy_before ||
        throw(ArgumentError("antenna checkpoint reservoir pre-source energy differs"))
    factor = _antenna_scale(st._envelope, s.source_time_before, s.inner.last_dt)
    replay = map(similar, s.fields.B)
    after, reconstructed = _antenna_reservoir_map!(
        replay,
        record.before,
        reservoir,
        factor,
        energy,
        receipt.polarity_before,
        before,
    )
    after == s.work.energy_after &&
        isequal(replay, s.fields.B) &&
        isequal(receipt, reconstructed) ||
        throw(ArgumentError("antenna checkpoint reservoir midpoint replay differs"))
    return nothing
end

# The Ohmic-only owner can be replayed directly from the represented current and ion force.
function _validate_antenna_ohmic_field(
    E::Array{T,D},
    J::Array{T,D},
    force::Array{T,D},
    η::T,
) where {D,T}
    for i in eachindex(E, J, force)
        expected = iszero(η) ? force[i] : _ohmic_field_value(force[i], η, J[i])
        isequal(E[i], expected) || throw(
            ArgumentError(
                "antenna transport checkpoint electric field disagrees with its carried ion force",
            ),
        )
    end
    return nothing
end

function _validate_antenna_transport_checkpoint(
    @nospecialize(s),
    st::AntennaHybridStepper{D,T},
) where {D,T}
    model = s.inner.model
    _validate_transport_density(s.fields.n, T(model.nfloor), "antenna checkpoint endpoint")
    s.floor_count == 0 ||
        throw(ArgumentError("antenna transport checkpoint requires an inactive density floor"))
    _validate_field_aligned_direction(model.closure, s.fields.B, T)

    # The complete exposed fields and the inner ion force have separate
    # backing even when the zero-resistivity case gives identical values.
    force = s.inner.Eforce
    public_fields = Tuple(a for v in values(s.fields) for a in (v isa Tuple ? v : (v,)))
    source_arrays =
        st._envelope === nothing ? s.profile : (s.profile..., s.envelope.times, s.envelope.gains)
    arrays = (public_fields..., force..., source_arrays...)
    for i in eachindex(arrays), j = 1:(i-1)
        _particle_arrays_mightalias(arrays[i], arrays[j]) && throw(
            ArgumentError(
                "antenna transport checkpoint field, force and source arrays must be independent",
            ),
        )
    end
    populations =
        haskey(s.inner, :particle_layout) ? _checkpoint_populations(s.inner.species, Val(D), T) :
        [_checkpoint_species(s.inner, Val(D), T)]
    _validate_hybrid_species(populations)
    for ps in populations
        _require_particle_ordinary_stores(ps, "antenna transport checkpoint")
        for a in arrays
            _mightalias_particle_storage(a, ps) && throw(
                ArgumentError(
                    "antenna transport checkpoint particle storage overlaps fields or source",
                ),
            )
        end
    end

    # With hyperresistivity, the field inventory also preserves the electric field and the
    # materialized current Laplacian. The friction of several species needs their moments.
    if iszero(model.ηH) && !haskey(s.inner, :friction)
        for c = 1:3
            _validate_antenna_ohmic_field(s.fields.E[c], s.fields.J[c], force[c], T(model.η))
        end
    end
    return nothing
end

function _validate_checkpoint_state(@nospecialize(s), st::AntennaHybridStepper{D,T}) where {D,T}
    pulse = st._envelope
    reservoir = st._reservoir
    reservoir === nothing || _antenna_reservoir_check_arithmetic(T)
    expected = _antenna_checkpoint_keys(st)
    _validate_checkpoint_container(s, expected)
    schema, policy = _antenna_checkpoint_policy(st)
    keys(s) == expected &&
        s.integrator === :antenna_hybrid &&
        s.schema_version === schema &&
        s.source_policy === policy ||
        throw(ArgumentError("unsupported antenna hybrid checkpoint schema or source phase"))
    s.profile isa NTuple{3,Array{T,D}} && isequal(s.profile, st._profile) ||
        throw(ArgumentError("antenna checkpoint profile must match the destination"))
    _validate_checkpoint_state(s.inner, st.inner)
    s.source_clock isa Tuple{T,Int,T} &&
        isequal(s.source_clock, (s.inner.time, s.inner.step, s.inner.last_dt)) ||
        throw(ArgumentError("antenna checkpoint source clock differs from its hybrid phase"))
    if pulse !== nothing
        envelope = _antenna_envelope_record(pulse)
        isequal(s.envelope, envelope) ||
            throw(ArgumentError("antenna checkpoint envelope must match the destination"))
        _antenna_hybrid_transport(st) &&
            typeof(s.envelope) !== typeof(envelope) &&
            throw(
                ArgumentError(
                    "antenna transport checkpoint envelope must use matching CPU vectors",
                ),
            )
    end
    if pulse !== nothing || reservoir !== nothing
        start = s.source_time_before
        time, step, dt = s.source_clock
        start isa T && (
            step == 0 ? isequal(start, zero(T)) :
            isfinite(start) &&
            0 <= start < time &&
            isequal(start + dt, time) &&
            (step == 1 ? iszero(start) : start > 0)
        ) || throw(ArgumentError("antenna checkpoint interval differs from its source clock"))
    end
    fields = _hybrid_field_state(st.inner.fields)
    _validate_checkpoint_fields(s.fields, fields)
    keys(s.fields) == keys(fields) ||
        throw(ArgumentError("antenna hybrid checkpoint field inventory differs"))
    for value in values(s.fields), a in (value isa Tuple ? value : (value,))
        a isa Array{T,D} && all(isfinite, a) ||
            throw(ArgumentError("antenna hybrid checkpoint fields must be finite ordinary arrays"))
    end
    isequal((s.fields.B, s.fields.E, s.fields.pe), (s.inner.B, s.inner.E, s.inner.pe)) ||
        throw(ArgumentError("antenna hybrid checkpoint field records disagree"))
    s.floor_count isa Int && 0 <= s.floor_count <= length(st.inner.fields.n) ||
        throw(ArgumentError("invalid antenna hybrid checkpoint floor count"))
    _antenna_hybrid_transport(st) && _validate_antenna_transport_checkpoint(s, st)
    s.work isa _AntennaHybridWork && all(x -> denominator(x) > 0, values(s.work)) ||
        throw(ArgumentError("invalid exact antenna hybrid checkpoint work"))
    w = s.work
    if s.inner.step == 0 || !st._active
        w == _empty_antenna_work() || throw(ArgumentError("inactive antenna work must be zero"))
    else
        w.energy_before >= 0 &&
            w.energy_after == _antenna_magnetic_energy(s.fields.B, st.inner.g) &&
            w.total == w.previous + (w.energy_after - w.energy_before) &&
            (s.inner.step > 1 || iszero(w.previous)) ||
            throw(ArgumentError("antenna checkpoint work disagrees with its field or phase"))
        if pulse !== nothing
            interval = _antenna_scale(pulse, s.source_time_before, s.inner.last_dt)
            iszero(interval) &&
                w.energy_before != w.energy_after &&
                throw(ArgumentError("a zero antenna envelope integral must deliver zero work"))
        end
    end
    reservoir === nothing || _validate_antenna_reservoir_checkpoint(s, st, reservoir)
    return nothing
end

function _restore_checkpoint_state!(
    st::AntennaHybridStepper{D,T},
    particles::_HybridPopulations{D,T},
    @nospecialize(s),
) where {D,T}
    _antenna_hybrid_storage(st, particles)
    _validate_checkpoint_state(s, st)
    saved = deepcopy(s)
    count = _validate_hybrid_checkpoint_restore(st.inner, particles, saved.inner)
    # Reserve the canonical particle stores before the shared restore publishes.
    records = particles isa ParticleSet ? (saved.inner,) : saved.inner.species
    for (ps, record) in zip(_pressure_populations(particles), records)
        n = length(record.weight)
        for a in (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)
            length(a) == n || sizehint!(a, n)
        end
    end
    _restore_validated_hybrid_checkpoint!(st.inner, particles, saved.inner, count)
    _restore_checkpoint_fields!(_hybrid_field_state(st.inner.fields), saved.fields)
    st.inner.fields.floor_count[] = saved.floor_count
    st._work[] = saved.work
    st._source_clock[] = saved.source_clock
    reservoir = st._reservoir
    st._source_time_before[] =
        st._envelope === nothing && reservoir === nothing ? zero(T) : saved.source_time_before
    if reservoir !== nothing
        record = saved.reservoir
        record.before === nothing || foreach(copyto!, reservoir.before, record.before)
        reservoir.last = record.last
    end
    return st
end

function save_checkpoint(
    path::AbstractString,
    st::AntennaHybridStepper{D,T},
    particles::_HybridPopulations{D,T},
) where {D,T}
    _acquire_antenna_hybrid!(st)
    try
        return _save_checkpoint(path, st, _checkpoint_state(st, particles))
    finally
        st._busy[] = false
    end
end

function load_checkpoint!(
    st::AntennaHybridStepper{D,T},
    particles::_HybridPopulations{D,T},
    path::AbstractString,
) where {D,T}
    _acquire_antenna_hybrid!(st)
    try
        return _restore_checkpoint_state!(st, particles, deserialize(path))
    finally
        st._busy[] = false
    end
end

function archive_run(
    path::AbstractString,
    st::AntennaHybridStepper{D,T},
    particles::_HybridPopulations{D,T};
    kwargs...,
) where {D,T}
    _acquire_antenna_hybrid!(st)
    try
        return _archive_run(path, st, _checkpoint_state(st, particles); kwargs...)
    finally
        st._busy[] = false
    end
end

function load_archive!(
    st::AntennaHybridStepper{D,T},
    particles::_HybridPopulations{D,T},
    path::AbstractString,
) where {D,T}
    _acquire_antenna_hybrid!(st)
    try
        return _restore_checkpoint_state!(st, particles, load_run(path).state)
    finally
        st._busy[] = false
    end
end
