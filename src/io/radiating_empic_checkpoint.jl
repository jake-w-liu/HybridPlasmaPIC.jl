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
const _VARIABLE_RADIATING_EMPIC_CHECKPOINT_FIELDS =
    (_RADIATING_EMPIC_CHECKPOINT_FIELDS..., :source_phase)
const _COUPLED_RADIATING_EMPIC_CHECKPOINT_FIELDS =
    (_RADIATING_EMPIC_CHECKPOINT_FIELDS..., :variable_dt, :source_phase)

function _radiating_empic_base_schema(st)
    schedule = _empic_collection(st.inner).schedule
    schedule isa _EMPICCoupledSchedule && return 6
    st.variable_dt && return schedule isa _EMPICEventSchedule ? 5 : 4
    schedule isa _EMPICEventSchedule && return 3
    return st.n_sub == 1 && schedule === nothing ? 1 : 2
end
# The second group retains the six phase policies and adds the receiver
# configuration plus its opening and closing cumulative transfers.
_radiating_empic_schema(st) = _radiating_empic_base_schema(st) + (st.receiver === nothing ? 0 : 6)

const _RADIATING_EMPIC_SOURCE_POLICIES = (
    :post_lorentz_pre_drift,
    :post_due_lorentz_pre_drift,
    :post_persistent_kick_pre_drift,
    :variable_post_due_lorentz_pre_drift,
    :variable_post_persistent_kick_pre_drift,
    :full_time_projected_euler_heun_radiation,
)

function _checkpoint_state(st::RadiatingEMPICStepper, species::AbstractVector)
    _validate_radiating_empic_binding(st, species)
    _validate_radiating_empic_boundary(st)
    version = _radiating_empic_schema(st)
    base = _radiating_empic_base_schema(st)
    state = (
        integrator = :radiating_empic,
        schema_version = version,
        source_policy = _RADIATING_EMPIC_SOURCE_POLICIES[base],
        inner = _checkpoint_state(st.inner, st.species),
        dt = st.dt,
        coefficients = st.coefficients,
        source_clock = st.source_clock,
        ledger = st.ledger,
    )
    if base == 6
        state = merge(state, (variable_dt = st.variable_dt, source_phase = st.source_phase))
    elseif st.variable_dt
        state = merge(state, (source_phase = st.source_phase,))
    end
    st.receiver === nothing && return state
    return merge(state, (receiver = st.receiver, receiver_history = st.receiver_history))
end

function _validate_checkpoint_state(s, st::RadiatingEMPICStepper{D,T}) where {D,T}
    version = _radiating_empic_schema(st)
    base = _radiating_empic_base_schema(st)
    fields = if base == 6
        _COUPLED_RADIATING_EMPIC_CHECKPOINT_FIELDS
    elseif st.variable_dt
        _VARIABLE_RADIATING_EMPIC_CHECKPOINT_FIELDS
    else
        _RADIATING_EMPIC_CHECKPOINT_FIELDS
    end
    st.receiver === nothing || (fields = (fields..., :receiver, :receiver_history))
    _validate_checkpoint_container(s, fields)
    keys(s) == fields &&
        s.integrator === :radiating_empic &&
        s.schema_version === version &&
        s.source_policy === _RADIATING_EMPIC_SOURCE_POLICIES[base] ||
        throw(ArgumentError("unsupported radiating EMPIC checkpoint schema or source phase"))
    isequal(s.dt, st.dt) &&
        s.dt isa T &&
        typeof(s.coefficients) === typeof(st.coefficients) &&
        isequal(s.coefficients, st.coefficients) ||
        throw(ArgumentError("radiating EMPIC source configuration differs"))
    _validate_checkpoint_state(s.inner, st.inner)
    inner = s.inner
    inner.integrator === :empic_collection &&
        inner.schema_version === _empic_collection_checkpoint_schema(st.inner) &&
        inner.relativistic === true &&
        inner.n_sub === st.n_sub &&
        inner.initialized === true &&
        isequal(inner.c, st.c) &&
        isequal(inner.shape, st.shape) &&
        inner.neutrality === :require &&
        isequal(inner.n0, st.background_charge) &&
        Tuple(inner.mobile) == st.mobile ||
        throw(ArgumentError("radiating EMPIC checkpoint requires its matching relativistic model"))
    s.source_clock isa Tuple{T,Int} && isequal(s.source_clock, (inner.time, inner.step)) ||
        throw(ArgumentError("radiating EMPIC checkpoint source and field clocks differ"))
    phase = get(s, :source_phase, nothing)
    if base == 6
        get(s, :variable_dt, nothing) === st.variable_dt ||
            throw(ArgumentError("radiating EMPIC full-time duration policy differs"))
        coupled = get(inner, :coupled_phase, nothing)
        coupled === nothing &&
            throw(ArgumentError("radiating EMPIC checkpoint requires its full-time phase"))
        _validate_radiating_coupled_source(st, coupled, phase, s.ledger, inner.step, inner.last_dt)
    else
        event = base in (3, 5) ? inner.event_phase : nothing
        _validate_radiating_empic_source_phase(
            st,
            phase,
            inner.time,
            inner.step,
            inner.last_dt,
            inner.last_sub_dt,
            event,
            s.ledger,
        )
        if !st.variable_dt && event === nothing
            intervals = Base.checked_mul(inner.step, st.n_sub)
            isequal(inner.time, _fixed_step_replayed_time(st.fast_dt, intervals)) || throw(
                ArgumentError(
                    "radiating EMPIC checkpoint time differs from the fixed field interval count",
                ),
            )
        end
    end
    if st.receiver !== nothing
        s.receiver isa _EMPICReceiver && isequal(s.receiver, st.receiver) ||
            throw(ArgumentError("radiating EMPIC receiver configuration differs"))
        _validate_empic_receiver(
            st,
            s.receiver_history,
            s.ledger,
            inner.step,
            inner.last_dt,
            inner.last_sub_dt,
            phase,
        )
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
    ledger = deepcopy(s.ledger::_EMPICRadiationLedger)
    phase = deepcopy(get(s, :source_phase, nothing))
    history = deepcopy(get(s, :receiver_history, nothing))
    # Preserve the collection's alias checks against the original incoming arrays.
    # It detaches the inner payload after those checks and before publication.
    _restore_checkpoint_state!(st.inner, st.species, s.inner)
    st.source_clock = s.source_clock
    st.source_phase = phase
    st.ledger = ledger
    st.receiver_history = history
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
