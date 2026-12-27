const _AMR_MAXWELL_CHECKPOINT_FIELDS = (
    :integrator,
    :schema_version,
    :policy,
    :dt,
    :levels,
    :field,
    :initial_energy,
    :splitting_work,
    :rounding_work,
    :latest,
)

const _AMR_MAXWELL_SOURCED_FIELDS = (_AMR_MAXWELL_CHECKPOINT_FIELDS..., :source)

_amr_maxwell_layout(st) = _amr_maxwell_level_layout(st._levels)
_amr_maxwell_level_layout(levels) = Tuple((band.level, band.subdivisions) for band in levels)

function _amr_maxwell_policy(st)
    if first(st._levels).moments !== nothing
        return st._source === nothing ? :dyadic_parent_moments_symmetric_split_v1 :
               :dyadic_parent_moments_symmetric_current_split_v1
    end
    return st._source === nothing ? :dyadic_leaf_magnetic_hodge_symmetric_split_v1 :
           :dyadic_leaf_magnetic_hodge_symmetric_current_split_v1
end

function _amr_maxwell_source_snapshot(source)
    impulse = source.impulse
    return (
        charge = copy(source.charge),
        impulse = impulse === nothing ? nothing : copy(impulse),
        last_work = source.last_work,
        total_work = source.total_work,
    )
end

function _amr_maxwell_physical_snapshot(st)
    _amr_maxwell_clock(st)
    source = st._source
    snapshot = (
        integrator = :adaptive_maxwell_multirate,
        schema_version = source === nothing ? 1 : 2,
        policy = _amr_maxwell_policy(st),
        dt = st.dt,
        levels = _amr_maxwell_layout(st),
        field = _amv_checkpoint_snapshot(st._field),
        initial_energy = st.initial_energy,
        splitting_work = st.splitting_work,
        rounding_work = st.rounding_work,
        latest = deepcopy(st._latest),
    )
    history = st._hierarchy_changes
    history === nothing || return _amr_maxwell_hierarchy_snapshot(snapshot, history, source)
    source === nothing && return snapshot
    return merge(snapshot, (source = _amr_maxwell_source_snapshot(source),))
end

function _amr_maxwell_checkpoint_snapshot(st)
    base = _amr_maxwell_synchronized_snapshot(st)
    st._pending === nothing && return base
    return merge(base, (schema_version = base.schema_version + 16, pending = deepcopy(st._pending)))
end

function _amr_maxwell_synchronized_snapshot(st)
    physical = _amr_maxwell_physical_snapshot(st)
    plan = st._partition
    plan === nothing && return physical
    grouping =
        (; plan.requested, leaf_costs = deepcopy(plan.leaf_costs), leaves = map(copy, plan.leaves))
    return merge(physical, (schema_version = physical.schema_version + 8, partition = grouping))
end

function _amr_maxwell_partition_payload(saved)
    _validate_checkpoint_container(saved, (:schema_version,))
    haskey(saved, :partition) || return saved, nothing
    saved.schema_version isa Int &&
        9 <= saved.schema_version <= 12 &&
        saved.partition !== nothing ||
        throw(ArgumentError("adaptive Maxwell partitioned checkpoint schema differs"))
    names = Tuple(k for k in keys(saved) if k !== :partition)
    physical = NamedTuple{names}(map(k -> getproperty(saved, k), names))
    return merge(physical, (schema_version = saved.schema_version - 8,)), saved.partition
end

_amrp_checkpoint_partition(::Nothing, field) = nothing
function _amrp_checkpoint_partition(record, field)
    names = (:requested, :leaf_costs, :leaves)
    _validate_checkpoint_container(record, names)
    keys(record) == names &&
        record.requested isa Int &&
        record.requested > 0 &&
        record.leaves isa Vector{Vector{Int}} &&
        (record.leaf_costs === nothing || record.leaf_costs isa Vector{_CompositeQ}) ||
        throw(ArgumentError("adaptive Maxwell checkpoint work partition layout differs"))
    _yee_check_independent_arrays(record.leaves)
    plan = _amrp_partition(field, record.requested, record.leaf_costs)
    isequal(plan.leaves, record.leaves) || throw(
        ArgumentError(
            "adaptive Maxwell checkpoint leaf ownership differs from the configured grouping",
        ),
    )
    return plan
end

function _amr_maxwell_checkpoint_transition(field, source, step; retimed = false)
    _validate_checkpoint_container(source, (:charge, :impulse, :last_work, :total_work))
    keys(source) == (:charge, :impulse, :last_work, :total_work) &&
        source.charge isa Vector{_CompositeQ} &&
        all(x -> x isa _CompositeQ && isfinite(x), (source.last_work, source.total_work)) ||
        throw(ArgumentError("adaptive Maxwell checkpoint source layout or work differs"))
    topology = field.topology
    charge = _ams_charge(topology, source.charge)
    impulse = source.impulse
    if impulse === nothing
        iszero(source.last_work) || throw(ArgumentError("missing current cannot do work"))
        opening = charge
    else
        impulse isa Vector{_CompositeQ} && any(!iszero, impulse) ||
            throw(ArgumentError("adaptive Maxwell checkpoint impulse layout or activity differs"))
        _ayt_values(impulse, length(topology.edges))
        Base.mightalias(charge, impulse) &&
            throw(ArgumentError("charge and impulse arrays overlap"))
        opening = _ams_charge(topology, charge + _amv_nodal_divergence(topology, impulse))
    end
    if iszero(step)
        impulse === nothing && (retimed || iszero(source.total_work)) ||
            throw(ArgumentError("unadvanced adaptive Maxwell checkpoint has source history"))
    end
    return (; opening, charge, impulse)
end

function _validate_checkpoint_state(incoming, st::AdaptiveMaxwellMultirate)
    if incoming isa NamedTuple && haskey(incoming, :pending)
        _amr_pending_replay(st, incoming)
        return nothing
    end
    saved, partition = _amr_maxwell_partition_payload(incoming)
    if saved.schema_version in (3, 4)
        _amr_maxwell_require_regrid_policy(st)
        _amr_maxwell_prepare_hierarchy_checkpoint(saved, st; partition)
        return nothing
    end
    _amr_maxwell_validate_physical_checkpoint(
        saved,
        st,
        _amrp_checkpoint_partition(partition, st._field),
    )
    return nothing
end

function _amr_maxwell_validate_physical_checkpoint(
    saved,
    st::AdaptiveMaxwellMultirate{T},
    partition,
) where {T}
    sourced = st._source !== nothing
    keys_expected = sourced ? _AMR_MAXWELL_SOURCED_FIELDS : _AMR_MAXWELL_CHECKPOINT_FIELDS
    policy = _amr_maxwell_policy(st)
    _validate_checkpoint_container(saved, keys_expected)
    keys(saved) == keys_expected &&
        saved.integrator === :adaptive_maxwell_multirate &&
        saved.schema_version === (sourced ? 2 : 1) &&
        saved.policy === policy &&
        saved.dt isa T &&
        isequal(saved.dt, st.dt) &&
        isequal(saved.levels, _amr_maxwell_layout(st)) || throw(
        ArgumentError("adaptive Maxwell checkpoint integration policy or configuration differs"),
    )
    field = st._field
    _validate_checkpoint_state(saved.field, field)
    work = (saved.initial_energy, saved.splitting_work, saved.rounding_work)
    all(x -> x isa _CompositeQ && isfinite(x), work) && saved.initial_energy >= 0 ||
        throw(ArgumentError("adaptive Maxwell multirate checkpoint work types differ"))
    endpoint = saved.field
    transition =
        sourced ? _amr_maxwell_checkpoint_transition(field, saved.source, endpoint.step) : nothing
    source_work = sourced ? saved.source.total_work : zero(_CompositeQ)
    e, b = _amv_fields(field, endpoint.electric, endpoint.magnetic)
    energy =
        partition === nothing ? _amr_maxwell_energy(field, e, b) :
        _amrp_admit_field(field, partition, e, b)
    energy == saved.initial_energy + saved.splitting_work + saved.rounding_work - source_work ||
        throw(ArgumentError("adaptive Maxwell multirate checkpoint cumulative work differs"))
    latest = saved.latest
    if iszero(endpoint.step)
        latest === nothing && iszero(saved.splitting_work) && iszero(saved.rounding_work) ||
            throw(ArgumentError("unadvanced adaptive Maxwell checkpoint has work history"))
        return nothing
    end
    iszero(rem(endpoint.step, st._substeps)) &&
        isequal(endpoint.last_dt, st._fast_dt) &&
        latest isa _AdaptiveMaxwellMultirateStep{T} ||
        throw(ArgumentError("adaptive Maxwell checkpoint needs a completed macro boundary"))
    arrays = (endpoint.electric, endpoint.magnetic, latest.electric, latest.magnetic)
    _yee_check_independent_arrays(arrays)
    e0, b0 = _amv_fields(field, latest.electric, latest.magnetic)
    replay = _amr_maxwell_candidate(field, st._levels, st.dt, e0, b0, transition; partition)
    isequal(endpoint.electric, replay.electric) &&
        isequal(endpoint.magnetic, replay.magnetic) &&
        isequal(latest.work, replay.work) &&
        isequal(endpoint.last_roundoff_work, replay.work.rounding) &&
        (!sourced || isequal(saved.source.last_work, replay.source_work)) ||
        throw(ArgumentError("adaptive Maxwell checkpoint macro step differs from replay"))
    if endpoint.step == st._substeps
        isequal(saved.initial_energy, replay.work.initial) &&
            isequal(saved.splitting_work, replay.work.splitting) &&
            isequal(saved.rounding_work, replay.work.rounding) &&
            isequal(source_work, replay.source_work) ||
            throw(ArgumentError("adaptive Maxwell multirate checkpoint first macro work differs"))
    end
    return nothing
end

function _amr_pending_replay(st, incoming)
    _validate_checkpoint_container(incoming, (:schema_version, :pending))
    p = incoming.pending
    p isa _AMRMaxwellPending &&
        incoming.schema_version isa Int &&
        incoming.schema_version in (17, 18, 19, 20, 25, 26, 27, 28) ||
        throw(ArgumentError("adaptive Maxwell pending phase or checkpoint schema differs"))
    names = Tuple(k for k in keys(incoming) if k !== :pending)
    saved = NamedTuple{names}(map(k -> getproperty(incoming, k), names))
    base = merge(saved, (schema_version = saved.schema_version - 16,))

    # Replay on a detached hierarchy. The destination may have a different
    # active topology and partition from the saved post-remesh segment.
    trial = deepcopy(st)
    trial._pending = nothing
    _amr_maxwell_restore_synchronized!(trial, base)
    0 < p.completed < trial._substeps ||
        throw(ArgumentError("adaptive Maxwell pending cursor is outside the current macro"))
    _yee_check_independent_arrays((p.opening_e, p.opening_b, p.displacement, p.flux))
    transition = p.transition
    current = if trial._source === nothing
        transition === nothing ||
            throw(ArgumentError("vacuum checkpoint contains a pending current"))
        nothing
    else
        _validate_checkpoint_container(transition, (:opening, :charge, :impulse))
        keys(transition) == (:opening, :charge, :impulse) &&
            transition.opening isa Vector{_CompositeQ} &&
            transition.charge isa Vector{_CompositeQ} &&
            (transition.impulse === nothing || transition.impulse isa Vector{_CompositeQ}) ||
            throw(ArgumentError("adaptive Maxwell pending current layout differs"))
        transition.impulse === nothing ? nothing :
        AdaptiveYeeCurrent(
            trial._field.topology,
            transition.opening,
            transition.charge,
            transition.impulse,
        )
    end
    _amr_maxwell_partial!(trial, p.completed, current)
    expected = trial._pending::_AMRMaxwellPending
    all(
        name -> isequal(getfield(expected, name), getfield(p, name)),
        fieldnames(_AMRMaxwellPending),
    ) || throw(ArgumentError("adaptive Maxwell unfinished stage differs from exact prefix replay"))
    return trial
end

function _amr_maxwell_restore_locked!(st, incoming)
    if incoming isa NamedTuple && haskey(incoming, :pending)
        trial = _amr_pending_replay(st, incoming)
        st._field, st._levels = trial._field, trial._levels
        st._fast_dt, st._substeps = trial._fast_dt, trial._substeps
        st.initial_energy, st.splitting_work, st.rounding_work =
            trial.initial_energy, trial.splitting_work, trial.rounding_work
        st._latest, st._hierarchy_changes = trial._latest, trial._hierarchy_changes
        st._partition, st._pending = trial._partition, trial._pending
        if st._source !== nothing
            target = st._source
            source = trial._source::_AdaptiveMaxwellMultirateSource
            target.charge, target.impulse = source.charge, source.impulse
            target.last_work, target.total_work = source.last_work, source.total_work
        end
    else
        _amr_maxwell_restore_synchronized!(st, incoming)
        st._pending = nothing
    end
    return st
end

function _amr_maxwell_restore_synchronized!(st, incoming)
    field = st._field
    _amv_storage(field)
    saved, record = _amr_maxwell_partition_payload(incoming)
    if saved.schema_version in (3, 4)
        _amr_maxwell_require_regrid_policy(st)
        return _amr_maxwell_restore_hierarchy!(st, saved; partition = record)
    end
    partition = _amrp_checkpoint_partition(record, field)
    _amr_maxwell_validate_physical_checkpoint(saved, st, partition)
    state = deepcopy(saved)
    endpoint = state.field
    _amv_publish!(
        field,
        endpoint.electric,
        endpoint.magnetic,
        endpoint.time,
        endpoint.step,
        endpoint.last_dt,
        endpoint.last_roundoff_work,
    )
    st.initial_energy, st.splitting_work, st.rounding_work =
        state.initial_energy, state.splitting_work, state.rounding_work
    st._latest = state.latest
    st._hierarchy_changes = nothing
    st._partition = partition
    source = st._source
    if source !== nothing
        saved_source = state.source
        source.charge, source.impulse = saved_source.charge, saved_source.impulse
        source.last_work, source.total_work = saved_source.last_work, saved_source.total_work
    end
    return st
end

function _checkpoint_state(st::AdaptiveMaxwellMultirate)
    _amr_maxwell_acquire(st)
    try
        saved = _amr_maxwell_checkpoint_snapshot(st)
        _validate_checkpoint_state(saved, st)
        return saved
    finally
        _amr_maxwell_release(st)
    end
end

function _restore_checkpoint_state!(st::AdaptiveMaxwellMultirate, saved)
    _amr_maxwell_acquire(st)
    try
        return _amr_maxwell_restore_locked!(st, saved)
    finally
        _amr_maxwell_release(st)
    end
end

function save_checkpoint(path::AbstractString, st::AdaptiveMaxwellMultirate)
    _amr_maxwell_acquire(st)
    try
        return _save_checkpoint(path, st, _amr_maxwell_checkpoint_snapshot(st))
    finally
        _amr_maxwell_release(st)
    end
end

function load_checkpoint!(st::AdaptiveMaxwellMultirate, path::AbstractString)
    return _restore_checkpoint_state!(st, deserialize(path))
end

function archive_run(
    path::AbstractString,
    st::AdaptiveMaxwellMultirate;
    rng_seed::Integer = 0,
    boundary_desc::AbstractString = "adaptive Yee axes $(st._field.topology.periodic_axes)",
    normalization::AbstractString = "epsilon0=1",
    kwargs...,
)
    _amr_maxwell_acquire(st)
    try
        return _archive_run(
            path,
            st,
            _amr_maxwell_checkpoint_snapshot(st);
            rng_seed,
            boundary_desc,
            normalization,
            kwargs...,
        )
    finally
        _amr_maxwell_release(st)
    end
end

function load_archive!(st::AdaptiveMaxwellMultirate, path::AbstractString)
    return _restore_checkpoint_state!(st, load_run(path).state)
end

include("adaptive_maxwell_multirate_regrid_checkpoint.jl")
