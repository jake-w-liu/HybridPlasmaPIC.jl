const _RADIATING_EMPIC_CHECKPOINT_FIELDS = (
    :integrator,
    :schema_version,
    :source_policy,
    :inner,
    :dt,
    :coefficients,
    :source_clock,
    :ledger,
)

function _radiating_empic_schema(st)
    schedule = _empic_collection(st.inner).schedule
    schedule isa _EMPICEventSchedule && return 3
    return st.n_sub == 1 && schedule === nothing ? 1 : 2
end
_radiating_empic_source_policy(version) =
    version == 1 ? :post_lorentz_pre_drift :
    version == 2 ? :post_due_lorentz_pre_drift : :post_persistent_kick_pre_drift

function _checkpoint_state(st::RadiatingEMPICStepper, species::AbstractVector)
    _validate_radiating_empic_binding(st, species)
    _validate_radiating_empic_boundary(st)
    version = _radiating_empic_schema(st)
    return (
        integrator = :radiating_empic,
        schema_version = version,
        source_policy = _radiating_empic_source_policy(version),
        inner = _checkpoint_state(st.inner, st.species),
        dt = st.dt,
        coefficients = st.coefficients,
        source_clock = st.source_clock,
        ledger = st.ledger,
    )
end

function _validate_checkpoint_state(s, st::RadiatingEMPICStepper{D,T}) where {D,T}
    _validate_checkpoint_container(s, _RADIATING_EMPIC_CHECKPOINT_FIELDS)
    version = _radiating_empic_schema(st)
    keys(s) == _RADIATING_EMPIC_CHECKPOINT_FIELDS &&
        s.integrator === :radiating_empic && s.schema_version === version &&
        s.source_policy === _radiating_empic_source_policy(version) ||
        throw(ArgumentError("unsupported radiating EMPIC checkpoint schema or source phase"))
    isequal(s.dt, st.dt) && s.dt isa T &&
        typeof(s.coefficients) === typeof(st.coefficients) &&
        isequal(s.coefficients, st.coefficients) ||
        throw(ArgumentError("radiating EMPIC source configuration differs"))
    _validate_checkpoint_state(s.inner, st.inner)
    inner = s.inner
    inner.integrator === :empic_collection &&
        inner.schema_version === _empic_collection_checkpoint_schema(st.inner) &&
        inner.relativistic === true && inner.n_sub === st.n_sub && inner.initialized === true &&
        isequal(inner.c, st.c) && isequal(inner.shape, st.shape) &&
        inner.neutrality === :require && all(inner.mobile) ||
        throw(ArgumentError("radiating EMPIC checkpoint requires its fixed relativistic model"))
    s.source_clock isa Tuple{T,Int} && isequal(s.source_clock, (inner.time, inner.step)) ||
        throw(ArgumentError("radiating EMPIC checkpoint source and field clocks differ"))
    inner.step == 0 || isequal(inner.last_dt, st.dt) ||
        throw(ArgumentError("radiating EMPIC checkpoint requires its fixed macro timestep history"))
    _validate_empic_radiation_ledger(s.ledger, inner.step, any(!iszero, st.coefficients))
    if version == 3
        phase = inner.event_phase
        _validate_radiating_empic_event(st, inner.step, phase.time, phase.report, s.ledger)
    else
        inner.step == 0 || isequal(inner.last_sub_dt, st.fast_dt) ||
            throw(ArgumentError("radiating EMPIC checkpoint requires its fixed field timestep history"))
        intervals = Base.checked_mul(inner.step, st.n_sub)
        isequal(inner.time, _fixed_step_replayed_time(st.fast_dt, intervals)) ||
            throw(ArgumentError("radiating EMPIC checkpoint time differs from the fixed field interval count"))
    end
    length(inner.species) == length(st.identities) ||
        throw(DimensionMismatch("radiating EMPIC checkpoint population count differs"))
    for (p, binding) in zip(inner.species, st.identities)
        isequal((length(p.weight), p.q, p.m), Base.tail(binding)) ||
            throw(ArgumentError("radiating EMPIC checkpoint requires matching counts and q/m"))
        all(a -> a isa Vector, (p.x..., p.v..., p.weight, p.id, p.tag)) ||
            throw(ArgumentError("radiating EMPIC checkpoint requires ordinary particle vectors"))
    end
    all(a -> a isa Array, _empic_collection_checkpoint_arrays(st.inner, inner.fields)) ||
        throw(ArgumentError("radiating EMPIC checkpoint requires ordinary field arrays"))
    return nothing
end

function _restore_checkpoint_state!(st::RadiatingEMPICStepper, species::AbstractVector, s)
    _validate_radiating_empic_binding(st, species; values = false)
    _validate_checkpoint_state(s, st)
    ledger = deepcopy(s.ledger)
    # Preserve the collection's alias checks against the original incoming arrays.
    # It detaches the inner payload after those checks and before publication.
    _restore_checkpoint_state!(st.inner, st.species, s.inner)
    st.source_clock = s.source_clock
    st.ledger = ledger
    st.initialized = true
    return st
end

function save_checkpoint(path::AbstractString, st::RadiatingEMPICStepper, species::AbstractVector)
    _acquire_radiating_empic!(st)
    try
        return _save_checkpoint(path, st, _checkpoint_state(st, species))
    finally
        st.busy[] = false
    end
end

function load_checkpoint!(st::RadiatingEMPICStepper, species::AbstractVector, path::AbstractString)
    _acquire_radiating_empic!(st)
    try
        return _restore_checkpoint_state!(st, species, deserialize(path))
    finally
        st.busy[] = false
    end
end

function archive_run(
    path::AbstractString,
    st::RadiatingEMPICStepper,
    species::AbstractVector;
    kwargs...,
)
    _acquire_radiating_empic!(st)
    try
        return _archive_run(path, st, _checkpoint_state(st, species); kwargs...)
    finally
        st.busy[] = false
    end
end

function load_archive!(st::RadiatingEMPICStepper, species::AbstractVector, path::AbstractString)
    _acquire_radiating_empic!(st)
    try
        return _restore_checkpoint_state!(st, species, load_run(path).state)
    finally
        st.busy[] = false
    end
end
