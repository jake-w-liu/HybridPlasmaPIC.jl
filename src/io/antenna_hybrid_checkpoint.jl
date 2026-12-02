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

function _checkpoint_state(
    st::AntennaHybridStepper{D,T},
    particles::_HybridPopulations{D,T},
) where {D,T}
    work = _antenna_hybrid_work(st)
    _antenna_hybrid_storage(st, particles)
    return (
        integrator = :antenna_hybrid,
        schema_version = 1,
        source_policy = :post_field_magnetic_work,
        inner = _checkpoint_state(st.inner, particles),
        fields = _hybrid_field_state(st.inner.fields),
        floor_count = st.inner.fields.floor_count[],
        profile = st._profile,
        source_clock = st._source_clock[],
        work = work,
    )
end

function _validate_checkpoint_state(s, st::AntennaHybridStepper{D,T}) where {D,T}
    _validate_checkpoint_container(s, _ANTENNA_HYBRID_CHECKPOINT_KEYS)
    keys(s) == _ANTENNA_HYBRID_CHECKPOINT_KEYS &&
        s.integrator === :antenna_hybrid &&
        s.schema_version === 1 &&
        s.source_policy === :post_field_magnetic_work ||
        throw(ArgumentError("unsupported antenna hybrid checkpoint schema or source phase"))
    s.profile isa NTuple{3,Array{T,D}} && isequal(s.profile, st._profile) ||
        throw(ArgumentError("antenna checkpoint profile must match the destination"))
    _validate_checkpoint_state(s.inner, st.inner)
    s.source_clock isa Tuple{T,Int,T} &&
        isequal(s.source_clock, (s.inner.time, s.inner.step, s.inner.last_dt)) ||
        throw(ArgumentError("antenna checkpoint source clock differs from its hybrid phase"))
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
    end
    return nothing
end

function _restore_checkpoint_state!(
    st::AntennaHybridStepper{D,T},
    particles::_HybridPopulations{D,T},
    s,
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
