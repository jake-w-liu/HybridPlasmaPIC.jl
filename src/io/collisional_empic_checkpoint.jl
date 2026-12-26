# Completed stochastic EMPIC boundaries extend the existing checkpoint owners.
# The nested generic collection state is the only physical particle/field payload.
const _COLLISIONAL_EMPIC_CHECKPOINT_FIELDS = (
    :integrator,
    :schema,
    :split_policy,
    :collision_position_policy,
    :collision_velocity_policy,
    :inner,
    :dt,
    :coulomb_log,
    :epsilon0,
    :weight_to_number,
    :u_floor,
    :angle_law,
    :rng,
    :rng_algorithm,
    :runtime,
    :phase,
    :initialized,
    :source_time,
    :source_count,
)
const _COLLISIONAL_EMPIC_ENDPOINT_FIELDS = (:last_work, :cumulative_work)
_collisional_empic_split_version(st) = st.split === :coulomb_field_coulomb ? 2 : 1
# Fixed charge sources (nonzero background or an immobile row) use distinct
# schemas, so all-mobile zero-background payloads and fixed-source payloads
# cannot be interchanged: 2/6 integer endpoint, 3/7 persistent event endpoint,
# 4/5 full-time endpoint. Schema 8 binds carried-half subcycling or fixed
# sources to the exact sequence of represented fast intervals. Schemas 9/10
# keep the opening witness for the two-sided coupled full-time policy.
function _collisional_empic_schema(st)
    fixed = _collisional_empic_fixed_sources(st)
    if _collisional_empic_fulltime(st)
        offset = st.split === :coulomb_field_coulomb ? 5 : 0
        return (fixed ? 5 : 4) + offset
    end
    _collisional_empic_persistent(st) && return fixed ? 7 : 3
    st.collision_velocity_policy === :integer_endpoint && return fixed ? 6 : 2
    return _collisional_empic_extended_carried(st) ? 8 : 1
end
function _collisional_empic_position_policy(st)
    if _collisional_empic_fulltime(st)
        return st.split === :coulomb_field_coulomb ? :coupled_macro_opening_and_endpoint :
               :coupled_macro_endpoint
    end
    return _collisional_empic_persistent(st) ? :persistent_event_endpoint : :new_integer
end

function _validate_collisional_empic_work(
    st,
    species,
    last_work,
    cumulative_work,
    initial_work,
    count,
)
    receipts =
        initial_work === nothing ? (last_work, cumulative_work) :
        (last_work, cumulative_work, initial_work)
    for work in receipts
        work isa _CollisionalEMPICWork && all(v -> denominator(v) > 0, work) ||
            throw(ArgumentError("collisional EMPIC work must contain two finite exact values"))
    end
    # Use the saved charges on restore. Destination values can be stale, and
    # a nonzero logarithm incident only on neutral rows cannot do work.
    if count == 0 || !_coulomb_active(species, st.coulomb_log, typeof(st.dt))
        all(iszero, last_work) &&
            all(iszero, cumulative_work) &&
            (initial_work === nothing || all(iszero, initial_work)) || throw(
            ArgumentError("collisional EMPIC checkpoint cannot have work before a source step"),
        )
    elseif count == 1
        isequal(last_work, cumulative_work) ||
            throw(ArgumentError("collisional EMPIC first-step work must match its cumulative work"))
        initial_work === nothing ||
            isequal(initial_work...) ||
            throw(
                ArgumentError("collisional EMPIC first collision must use the physical time level"),
            )
    end
    return nothing
end

function _checkpoint_state(st::CollisionalEMPICStepper, species::AbstractVector)
    _validate_collisional_empic_binding(st, species)
    _validate_collisional_empic_boundary(st)
    _validate_collisional_empic_rngs(st)
    endpoint = st.collision_velocity_policy === :integer_endpoint
    split_version = _collisional_empic_split_version(st)
    state = (
        integrator = :collisional_empic,
        schema = _collisional_empic_schema(st),
        split_policy = split_version,
        collision_position_policy = _collisional_empic_position_policy(st),
        collision_velocity_policy = st.collision_velocity_policy,
        inner = _collisional_empic_fulltime(st) ?
                _empic_coupled_checkpoint_state(st.inner, st.species; endpoint_owner = true) :
                _checkpoint_state(st.inner, st.species),
        dt = st.dt,
        coulomb_log = copy(st.coulomb_log),
        epsilon0 = st.epsilon0,
        weight_to_number = st.weight_to_number,
        u_floor = st.u_floor,
        angle_law = st.angle_law,
        rng = deepcopy(st.rng),
        rng_algorithm = typeof(st.rng),
        runtime = _collisional_runtime(),
        phase = :ready,
        initialized = true,
        source_time = st.source_time,
        source_count = st.source_count,
    )
    if _collisional_empic_fulltime(st)
        saved = merge(state, (source_rng_before = deepcopy(st.last_source_rng),))
        _validate_collisional_empic_fulltime_replay(st, saved)
        return saved
    end
    endpoint || return state
    initial_work = split_version == 2 ? st.last_initial_work : nothing
    _validate_collisional_empic_work(
        st,
        state.inner.species,
        st.last_work,
        st.cumulative_work,
        initial_work,
        st.source_count,
    )
    work_state = merge(
        state,
        (last_work = deepcopy(st.last_work), cumulative_work = deepcopy(st.cumulative_work)),
    )
    split_version == 1 && return work_state
    return merge(work_state, (last_initial_work = deepcopy(initial_work),))
end

function _validate_collisional_empic_fulltime_replay(
    st::CollisionalEMPICStepper{D,T},
    saved,
) where {D,T}
    previous_rng = saved.source_rng_before
    inner = saved.inner
    if iszero(saved.source_count)
        previous_rng === nothing ||
            throw(ArgumentError("initial full-time Coulomb state has an opening RNG witness"))
        return nothing
    end
    report = inner.coupled_phase.report
    report isa NamedTuple || throw(ArgumentError("missing accepted full-time Coulomb field report"))
    symmetric = st.split === :coulomb_field_coulomb
    haskey(report, :opening_coulomb) == symmetric ||
        throw(ArgumentError("full-time Coulomb opening receipt differs from its split"))
    opening = symmetric ? report.opening_coulomb : nothing
    if symmetric
        opening isa NamedTuple &&
            keys(opening) == (:before, :transfer) &&
            opening.transfer isa _EMPICEndpointCoulombTransfer ||
            throw(ArgumentError("invalid full-time Coulomb opening witness"))
    end
    before = last(report.intervals).high.species
    active = _coulomb_active(before, st.coulomb_log, T)
    if !active
        ledger = inner.coupled_phase.endpoint_coulomb
        previous_rng === nothing &&
            (!symmetric || opening.before === nothing) &&
            ledger isa _EMPICEndpointCoulombLedger &&
            ledger.total == _ec_zero_coulomb() &&
            _ec_identical(before, inner.species) ||
            throw(ArgumentError("inactive full-time Coulomb endpoint changed its source state"))
        return nothing
    end
    if !(previous_rng isa Random.Xoshiro && saved.rng isa Random.Xoshiro)
        throw(ArgumentError("full-time Coulomb replay requires both Xoshiro states"))
    end
    _validate_collisional_rng_pair(previous_rng, saved.rng, "full-time Coulomb checkpoint witness")
    _validate_checkpoint_configuration(
        (
            saved = inner,
            live = st.species,
            workspace = st.workspace,
            rngs = (st.rng, st.candidate_rng),
        ),
        st.inner,
        (previous_rng,),
    )
    particles = [_checkpoint_species(deepcopy(record), Val(D), T) for record in before]
    observed = deepcopy(previous_rng)
    duration = symmetric ? _collisional_empic_half_duration(inner.last_dt) : inner.last_dt
    if symmetric
        opening.before isa Vector ||
            throw(ArgumentError("active full-time Coulomb opening lacks its particle witness"))
        initial = [_checkpoint_species(deepcopy(record), Val(D), T) for record in opening.before]
        _collisional_empic_scatter!(st, initial, duration; rng = observed)
        _ec_species_records_equal(first(report.intervals).origin.species, initial) ||
            throw(ArgumentError("full-time Coulomb opening velocities differ from replay"))
    end
    _collisional_empic_scatter!(st, particles, duration; rng = observed)
    _ec_species_records_equal(inner.species, particles) && all(
        name -> isequal(getfield(observed, name), getfield(saved.rng, name)),
        fieldnames(typeof(observed)),
    ) || throw(ArgumentError("full-time Coulomb velocity or RNG transition differs from replay"))
    return nothing
end

function _validate_checkpoint_state(s, st::CollisionalEMPICStepper{D,T}) where {D,T}
    _validate_checkpoint_container(s, _COLLISIONAL_EMPIC_CHECKPOINT_FIELDS)
    endpoint = st.collision_velocity_policy === :integer_endpoint
    split_version = _collisional_empic_split_version(st)
    s.integrator === :collisional_empic &&
        s.schema === _collisional_empic_schema(st) &&
        s.split_policy === split_version ||
        throw(ArgumentError("unsupported collisional EMPIC checkpoint schema or split policy"))
    s.collision_position_policy === _collisional_empic_position_policy(st) &&
        s.collision_velocity_policy === st.collision_velocity_policy ||
        throw(ArgumentError("collisional EMPIC checkpoint collision phase does not match"))
    if _collisional_empic_fulltime(st)
        _validate_checkpoint_container(s, (:source_rng_before,))
        keys(s) == (_COLLISIONAL_EMPIC_CHECKPOINT_FIELDS..., :source_rng_before) ||
            throw(ArgumentError("full-time Coulomb checkpoint inventory differs"))
    elseif haskey(s, :source_rng_before)
        throw(ArgumentError("unexpected full-time Coulomb opening RNG witness"))
    end
    if endpoint
        _validate_checkpoint_container(s, _COLLISIONAL_EMPIC_ENDPOINT_FIELDS)
    elseif any(k -> haskey(s, k), _COLLISIONAL_EMPIC_ENDPOINT_FIELDS)
        throw(ArgumentError("carried-half checkpoints cannot contain endpoint work"))
    end
    if endpoint && split_version == 2
        _validate_checkpoint_container(s, (:last_initial_work,))
        s.last_initial_work isa _CollisionalEMPICWork ||
            throw(ArgumentError("two-sided collisional EMPIC checkpoints require initial work"))
    elseif haskey(s, :last_initial_work)
        throw(ArgumentError("unexpected carried integer-endpoint opening work"))
    end
    isequal(s.runtime, _collisional_runtime()) || throw(
        ArgumentError("collisional EMPIC checkpoint requires the same Julia runtime and platform"),
    )
    s.phase === :ready && s.initialized === true || throw(
        ArgumentError("collisional EMPIC checkpoint must be an initialized completed boundary"),
    )
    _validate_checkpoint_state(s.inner, st.inner)
    s.inner.integrator === :empic_collection &&
        s.inner.particle_layout === :collection &&
        s.inner.schema_version === _empic_collection_checkpoint_schema(st.inner) &&
        s.inner.initialized === true &&
        s.inner.relativistic === false &&
        s.inner.n_sub === st.n_sub &&
        _collisional_empic_matching_mobility(s.inner.mobile, st.mobile_binding) &&
        s.inner.n0 == st.background_binding &&
        s.inner.neutrality === :require || throw(
        ArgumentError(
            "collisional EMPIC checkpoint requires its fixed generic electromagnetic collection",
        ),
    )
    isequal(s.inner.c, st.c) &&
        isequal(s.inner.shape, st.shape) &&
        isequal(s.inner.charge_rtol, st.charge_rtol) || throw(
        ArgumentError(
            "collisional EMPIC checkpoint field configuration must match the destination",
        ),
    )
    for name in (:dt, :epsilon0, :weight_to_number, :u_floor)
        value = getproperty(s, name)
        value isa T && isequal(value, getfield(st, name)) ||
            throw(ArgumentError("collisional EMPIC checkpoint $name must match the destination"))
    end
    s.angle_law === st.angle_law ||
        throw(ArgumentError("collisional EMPIC checkpoint angle law must match the destination"))
    # Stored weights deposit with unit Maxwell coefficient: the collision
    # permittivity must equal the physical count conversion in these units.
    isfinite(s.epsilon0) && s.epsilon0 > zero(T) && isequal(s.epsilon0, s.weight_to_number) ||
        throw(
            ArgumentError(
                "collisional EMPIC checkpoint requires equal positive epsilon0 and weight_to_number",
            ),
        )
    typeof(s.coulomb_log) === typeof(st.coulomb_log) && isequal(s.coulomb_log, st.log_binding) ||
        throw(
            ArgumentError(
                "collisional EMPIC checkpoint Coulomb logarithms must match the destination",
            ),
        )
    s.source_time isa T &&
        isequal(s.source_time, s.inner.time) &&
        s.source_count isa Int &&
        s.source_count == s.inner.step || throw(
        ArgumentError("collisional EMPIC checkpoint source ledger must match its field clock"),
    )
    _validate_collisional_empic_history(
        st,
        s.source_time,
        s.source_count,
        s.inner.last_dt,
        s.inner.last_sub_dt,
        s.inner,
    )
    length(s.inner.species) == length(st.identities) || throw(
        ArgumentError("collisional EMPIC checkpoint species count must match the destination"),
    )
    initial_work = endpoint && split_version == 2 ? s.last_initial_work : nothing
    endpoint && _validate_collisional_empic_work(
        st,
        s.inner.species,
        s.last_work,
        s.cumulative_work,
        initial_work,
        s.source_count,
    )
    for a in eachindex(st.identities)
        p = s.inner.species[a]
        isequal((length(p.weight), p.q, p.m), st.identities[a]) || throw(
            ArgumentError(
                "collisional EMPIC checkpoint particle counts, charges and masses must match",
            ),
        )
        all(array -> array isa Vector, (p.x..., p.v..., p.weight, p.id, p.tag)) || throw(
            ArgumentError("collisional EMPIC checkpoint requires standard Vector particle storage"),
        )
    end
    all(array -> array isa Array, _empic_collection_checkpoint_arrays(st.inner, s.inner.fields)) ||
        throw(ArgumentError("collisional EMPIC checkpoint requires standard Array field storage"))
    s.rng_algorithm === typeof(st.rng) && typeof(s.rng) === typeof(st.rng) || throw(
        ArgumentError("collisional EMPIC checkpoint RNG algorithm must match the destination"),
    )
    _validate_collisional_empic_rngs(st)
    _validate_collisional_rng(s.rng)
    # An RNG can retain mutable seed metadata. Reject links before deepcopy can
    # hide them, including links to an uninitialized destination's particle leaves.
    _validate_checkpoint_configuration(
        (
            inner = s.inner,
            logs = s.coulomb_log,
            work = endpoint ? (s.last_work, s.cumulative_work, initial_work) : nothing,
            live_species = st.species,
            identities = st.identities,
            workspace = st.workspace,
            live_logs = st.coulomb_log,
            log_binding = st.log_binding,
            live_rng = st.rng,
            candidate_rng = st.candidate_rng,
        ),
        st.inner,
        (s.rng,),
    )
    _collisional_empic_fulltime(st) && _validate_collisional_empic_fulltime_replay(st, s)
    return nothing
end

function _restore_checkpoint_state!(st::CollisionalEMPICStepper, species::AbstractVector, s)
    _validate_collisional_empic_binding(st, species; values = false)
    _validate_checkpoint_state(s, st)
    # Fixed ordinary Vector destinations and all three RNG structural states
    # have passed preflight. Detach the entire incoming graph before publication.
    saved = deepcopy(s)
    _validate_checkpoint_state(saved, st)
    endpoint = st.collision_velocity_policy === :integer_endpoint
    last_work = endpoint ? saved.last_work : _zero_collisional_empic_work()
    cumulative_work = endpoint ? saved.cumulative_work : _zero_collisional_empic_work()
    last_initial_work =
        endpoint && _collisional_empic_split_version(st) == 2 ? saved.last_initial_work :
        _zero_collisional_empic_work()
    # The canonical nested restore completes its own validation, detachment and
    # capacity reservation before its first public store. Counts cannot change.
    # Stock RNG copy! then only copies the already validated fixed-size state and
    # caches, plus typed metadata; it cannot discover a size mismatch afterward.
    opening = nothing
    if _collisional_empic_fulltime(st)
        opening = saved.source_rng_before
        opening isa Union{Nothing,typeof(st.rng)} ||
            throw(ArgumentError("full-time Coulomb opening RNG has the wrong algorithm"))
        _restore_empic_coupled_checkpoint!(
            st.inner,
            st.species,
            saved.inner,
            st.grid;
            endpoint_owner = true,
        )
    else
        _restore_checkpoint_state!(st.inner, st.species, saved.inner)
    end
    copy!(st.rng, saved.rng)
    st.source_time = saved.source_time
    st.source_count = saved.source_count
    st.last_work = last_work
    st.last_initial_work = last_initial_work
    st.cumulative_work = cumulative_work
    st.last_source_rng = opening
    st.phase = :ready
    return st
end

function save_checkpoint(path::AbstractString, st::CollisionalEMPICStepper, species::AbstractVector)
    _acquire_collisional_empic!(st)
    try
        return _save_checkpoint(path, st, _checkpoint_state(st, species))
    finally
        st.busy[] = false
    end
end

function load_checkpoint!(
    st::CollisionalEMPICStepper,
    species::AbstractVector,
    path::AbstractString,
)
    _acquire_collisional_empic!(st)
    try
        return _restore_checkpoint_state!(st, species, deserialize(path))
    finally
        st.busy[] = false
    end
end

function load_archive!(st::CollisionalEMPICStepper, species::AbstractVector, path::AbstractString)
    _acquire_collisional_empic!(st)
    try
        return _restore_checkpoint_state!(st, species, load_run(path).state)
    finally
        st.busy[] = false
    end
end
