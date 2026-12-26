# Complete ES–Coulomb boundaries use the existing nested ES physical state.
include("collisional_es_accounting_checkpoint.jl")
const _COLLISIONAL_ESPIC_CHECKPOINT_FIELDS = (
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

function _collisional_espic_checkpoint_policy(st)
    if _collisional_espic_synchronous(st)
        schema = st.accounting === nothing ? 2 : 3
        return (; schema, split = 2, position = :old_and_new_integer, velocity = :full_time)
    end
    return (schema = 1, split = 1, position = :new_integer, velocity = :carried_half)
end

function _collisional_espic_saved_last_dt(s, st)
    _collisional_espic_synchronous(st) || return s.inner.last_dt
    source_last_dt = get(s, :source_last_dt, nothing)
    source_last_dt === nothing &&
        throw(ArgumentError("synchronous collisional ES checkpoint requires its source timestep"))
    return source_last_dt
end

function _checkpoint_state(st::CollisionalElectrostaticPIC, species::AbstractVector)
    _validate_collisional_espic_binding(st, species)
    _validate_collisional_espic_boundary(st)
    _validate_collisional_espic_rngs(st)
    policy = _collisional_espic_checkpoint_policy(st)
    state = (
        integrator = :collisional_espic,
        schema = policy.schema,
        # Accounted Verlet replays its last collision. Policy 4 identifies
        # the exact weight trial. Policy 2 retains the historical comparison.
        split_policy = st.accounting !== nothing && !st.accounting.last_legacy_weights ? 4 :
                       policy.split,
        collision_position_policy = policy.position,
        collision_velocity_policy = policy.velocity,
        inner = _checkpoint_state(st.inner, st.species),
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
    _collisional_espic_synchronous(st) &&
        (state = merge(state, (source_last_dt = st.source_last_dt,)))
    ledger = st.accounting
    ledger === nothing && return state
    source_accounting = deepcopy((
        runs = ledger.runs,
        initial = ledger.initial,
        cumulative = ledger.cumulative,
        last = ledger.last,
    ))
    state = merge(state, (; source_accounting))
    _ces_validate_accounting_checkpoint(st, state)
    return state
end

function _validate_checkpoint_state(s, st::CollisionalElectrostaticPIC{D,T}) where {D,T}
    fields =
        _collisional_espic_synchronous(st) ?
        (_COLLISIONAL_ESPIC_CHECKPOINT_FIELDS..., :source_last_dt) :
        _COLLISIONAL_ESPIC_CHECKPOINT_FIELDS
    if st.accounting !== nothing
        fields = (fields..., :source_accounting)
    end
    _validate_checkpoint_container(s, fields)
    if st.accounting !== nothing
        keys(s) == fields || throw(ArgumentError("unsupported collisional ES accounting fields"))
    elseif haskey(s, :source_accounting)
        throw(ArgumentError("collisional ES checkpoint requires matching source accounting"))
    end
    policy = _collisional_espic_checkpoint_policy(st)
    s.integrator === :collisional_espic &&
        s.schema === policy.schema &&
        (s.split_policy === policy.split || (st.accounting !== nothing && s.split_policy === 4)) ||
        throw(ArgumentError("unsupported collisional ES checkpoint schema or split policy"))
    s.collision_position_policy === policy.position &&
        s.collision_velocity_policy === policy.velocity ||
        throw(ArgumentError("collisional ES checkpoint collision phase does not match"))
    isequal(s.runtime, _collisional_runtime()) || throw(
        ArgumentError("collisional ES checkpoint requires the same Julia runtime and platform"),
    )
    s.phase === :ready && s.initialized === true ||
        throw(ArgumentError("collisional ES checkpoint must be an initialized completed boundary"))
    _validate_checkpoint_state(s.inner, st.inner)
    s.inner.integrator === :espic_collection &&
        s.inner.particle_layout === :collection &&
        s.inner.schema_version === _espic_collection_schema(st.inner) &&
        s.inner.initialized === true &&
        _particle_stored_zero(s.inner.n0) &&
        s.inner.neutrality === :require &&
        isequal(s.inner.charge_rtol, st.charge_rtol) || throw(
        ArgumentError(
            "collisional ES checkpoint requires its fixed electrostatic collection policy",
        ),
    )
    for name in (:dt, :epsilon0, :weight_to_number, :u_floor)
        value = getproperty(s, name)
        value isa T && isequal(value, getfield(st, name)) ||
            throw(ArgumentError("collisional ES checkpoint $name must match the destination"))
    end
    s.angle_law === st.angle_law ||
        throw(ArgumentError("collisional ES checkpoint angle law must match the destination"))
    # Poisson and field energy use unit coefficients for stored weights.
    isfinite(s.epsilon0) && s.epsilon0 > zero(T) && isequal(s.epsilon0, s.weight_to_number) ||
        throw(
            ArgumentError(
                "collisional ES checkpoint requires equal positive epsilon0 and weight_to_number",
            ),
        )
    typeof(s.coulomb_log) === typeof(st.coulomb_log) && isequal(s.coulomb_log, st.log_binding) ||
        throw(
            ArgumentError(
                "collisional ES checkpoint Coulomb logarithms must match the destination",
            ),
        )
    # ES has no inner clock. The wrapper clock is authoritative; do not infer
    # time from count*h, whose rounding history differs from stored additions.
    _validate_collisional_espic_history(
        st,
        s.source_time,
        s.source_count,
        _collisional_espic_saved_last_dt(s, st),
        s.inner.primed,
        s.inner.last_dt,
    )
    length(s.inner.species) == length(st.identities) &&
        axes(s.inner.species, 1) == Base.OneTo(length(st.identities)) || throw(
        ArgumentError("collisional ES checkpoint requires matching ordered population records"),
    )
    for a in eachindex(st.identities)
        p = s.inner.species[a]
        isequal((length(p.weight), p.q, p.m), st.identities[a]) || throw(
            ArgumentError(
                "collisional ES checkpoint particle counts, charges and masses must match",
            ),
        )
        all(array -> array isa Vector, (p.x..., p.v..., p.weight, p.id, p.tag)) || throw(
            ArgumentError("collisional ES checkpoint requires standard Vector particle storage"),
        )
    end
    fields = (s.inner.E..., s.inner.ne)
    for (i, array) in enumerate(fields)
        array isa Array ||
            throw(ArgumentError("collisional ES checkpoint requires standard Array field storage"))
        for j = 1:(i-1)
            _particle_arrays_mightalias(array, fields[j]) && throw(
                ArgumentError("collisional ES checkpoint physical fields must be independent"),
            )
        end
    end
    s.rng_algorithm === typeof(st.rng) && typeof(s.rng) === typeof(st.rng) ||
        throw(ArgumentError("collisional ES checkpoint RNG algorithm must match the destination"))
    _validate_collisional_espic_rngs(st)
    _validate_collisional_rng(s.rng)
    # Reject retained incoming/live RNG links before deepcopy can hide them.
    _validate_checkpoint_configuration(
        (
            inner = s.inner,
            logs = s.coulomb_log,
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
    st.accounting === nothing || _ces_validate_accounting_checkpoint(st, s)
    return nothing
end

function _restore_checkpoint_state!(st::CollisionalElectrostaticPIC, species::AbstractVector, s)
    _validate_collisional_espic_binding(st, species; values = false)
    _validate_checkpoint_state(s, st)
    # Detach every incoming leaf, including RNG metadata, before publication.
    saved = deepcopy(s)
    _validate_checkpoint_state(saved, st)
    last_dt = _collisional_espic_saved_last_dt(saved, st)
    ledger = st.accounting
    ledger === nothing || _ces_replay_accounting!(st, saved)
    # The collection loader validates the destinations before its first store. Fixed matching
    # Vector counts avoid particle resizing. All stock RNG state/cache sizes passed preflight.
    _restore_checkpoint_state!(st.inner, st.species, saved.inner)
    copy!(st.rng, saved.rng)
    st.source_time = saved.source_time
    st.source_count = saved.source_count
    st.source_last_dt = last_dt
    if ledger !== nothing
        source = saved.source_accounting
        ledger.runs = source.runs
        ledger.initial = source.initial
        ledger.cumulative = source.cumulative
        ledger.last = source.last
        ledger.last_legacy_weights = saved.split_policy == 2
    end
    st.phase = :ready
    return st
end

function save_checkpoint(
    path::AbstractString,
    st::CollisionalElectrostaticPIC,
    species::AbstractVector,
)
    _acquire_collisional_espic!(st)
    try
        return _save_checkpoint(path, st, _checkpoint_state(st, species))
    finally
        st.busy[] = false
    end
end

function load_checkpoint!(
    st::CollisionalElectrostaticPIC,
    species::AbstractVector,
    path::AbstractString,
)
    _acquire_collisional_espic!(st)
    try
        return _restore_checkpoint_state!(st, species, deserialize(path))
    finally
        st.busy[] = false
    end
end

"Verify the archive checksum and restore the particles, the source clock and the random numbers."
function load_archive!(
    st::CollisionalElectrostaticPIC,
    species::AbstractVector,
    path::AbstractString,
)
    _acquire_collisional_espic!(st)
    try
        return _restore_checkpoint_state!(st, species, load_run(path).state)
    finally
        st.busy[] = false
    end
end
