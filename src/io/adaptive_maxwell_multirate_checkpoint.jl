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

_amr_maxwell_layout(st) = Tuple((band.level, band.subdivisions) for band in st._levels)

function _amr_maxwell_checkpoint_snapshot(st)
    _amr_maxwell_clock(st)
    return (
        integrator = :adaptive_maxwell_multirate,
        schema_version = 1,
        policy = :dyadic_leaf_magnetic_hodge_symmetric_split_v1,
        dt = st.dt,
        levels = _amr_maxwell_layout(st),
        field = _amv_checkpoint_snapshot(st._field),
        initial_energy = st.initial_energy,
        splitting_work = st.splitting_work,
        rounding_work = st.rounding_work,
        latest = deepcopy(st._latest),
    )
end

function _validate_checkpoint_state(saved, st::AdaptiveMaxwellMultirate{T}) where {T}
    _validate_checkpoint_container(saved, _AMR_MAXWELL_CHECKPOINT_FIELDS)
    keys(saved) == _AMR_MAXWELL_CHECKPOINT_FIELDS &&
        saved.integrator === :adaptive_maxwell_multirate &&
        saved.schema_version === 1 &&
        saved.policy === :dyadic_leaf_magnetic_hodge_symmetric_split_v1 &&
        saved.dt isa T && isequal(saved.dt, st.dt) &&
        isequal(saved.levels, _amr_maxwell_layout(st)) ||
        throw(ArgumentError("adaptive Maxwell checkpoint integration policy or configuration differs"))
    field = st._field
    _validate_checkpoint_state(saved.field, field)
    work = (saved.initial_energy, saved.splitting_work, saved.rounding_work)
    all(x -> x isa _CompositeQ && isfinite(x), work) && saved.initial_energy >= 0 ||
        throw(ArgumentError("adaptive Maxwell multirate checkpoint work types differ"))
    endpoint = saved.field
    e, b = _amv_fields(field, endpoint.electric, endpoint.magnetic)
    energy = _amr_maxwell_energy(field, e, b)
    energy == saved.initial_energy + saved.splitting_work + saved.rounding_work ||
        throw(ArgumentError("adaptive Maxwell multirate checkpoint cumulative work differs"))
    latest = saved.latest
    if iszero(endpoint.step)
        latest === nothing && iszero(saved.splitting_work) && iszero(saved.rounding_work) ||
            throw(ArgumentError("unadvanced adaptive Maxwell checkpoint has work history"))
        return nothing
    end
    iszero(rem(endpoint.step, st._substeps)) && isequal(endpoint.last_dt, st._fast_dt) &&
        latest isa _AdaptiveMaxwellMultirateStep{T} ||
        throw(ArgumentError("adaptive Maxwell checkpoint needs a completed macro boundary"))
    arrays = (endpoint.electric, endpoint.magnetic, latest.electric, latest.magnetic)
    _yee_check_independent_arrays(arrays)
    e0, b0 = _amv_fields(field, latest.electric, latest.magnetic)
    replay = _amr_maxwell_candidate(st, e0, b0)
    isequal(endpoint.electric, replay.electric) && isequal(endpoint.magnetic, replay.magnetic) &&
        isequal(latest.work, replay.work) &&
        isequal(endpoint.last_roundoff_work, replay.work.rounding) ||
        throw(ArgumentError("adaptive Maxwell checkpoint macro step differs from replay"))
    if endpoint.step == st._substeps
        isequal(saved.initial_energy, replay.work.initial) &&
            isequal(saved.splitting_work, replay.work.splitting) &&
            isequal(saved.rounding_work, replay.work.rounding) ||
            throw(ArgumentError("adaptive Maxwell multirate checkpoint first macro work differs"))
    end
    return nothing
end

function _amr_maxwell_restore_locked!(st, saved)
    field = st._field
    _amv_storage(field)
    _validate_checkpoint_state(saved, st)
    state = deepcopy(saved)
    endpoint = state.field
    _amv_publish!(
        field, endpoint.electric, endpoint.magnetic, endpoint.time, endpoint.step, endpoint.last_dt,
        endpoint.last_roundoff_work,
    )
    st.initial_energy, st.splitting_work, st.rounding_work =
        state.initial_energy, state.splitting_work, state.rounding_work
    st._latest = state.latest
    return st
end

function _checkpoint_state(st::AdaptiveMaxwellMultirate)
    _amv_acquire(st._field)
    try
        saved = _amr_maxwell_checkpoint_snapshot(st)
        _validate_checkpoint_state(saved, st)
        return saved
    finally
        _amv_release(st._field)
    end
end

function _restore_checkpoint_state!(st::AdaptiveMaxwellMultirate, saved)
    _amv_acquire(st._field)
    try
        return _amr_maxwell_restore_locked!(st, saved)
    finally
        _amv_release(st._field)
    end
end

function save_checkpoint(path::AbstractString, st::AdaptiveMaxwellMultirate)
    _amv_acquire(st._field)
    try
        return _save_checkpoint(path, st, _amr_maxwell_checkpoint_snapshot(st))
    finally
        _amv_release(st._field)
    end
end

function load_checkpoint!(st::AdaptiveMaxwellMultirate, path::AbstractString)
    return _restore_checkpoint_state!(st, deserialize(path))
end

function archive_run(
    path::AbstractString,
    st::AdaptiveMaxwellMultirate;
    boundary_desc::AbstractString = "adaptive Yee axes $(st._field.topology.periodic_axes)",
    normalization::AbstractString = "epsilon0=1",
    kwargs...,
)
    _amv_acquire(st._field)
    try
        return _archive_run(
            path, st, _amr_maxwell_checkpoint_snapshot(st); boundary_desc, normalization, kwargs...,
        )
    finally
        _amv_release(st._field)
    end
end

function load_archive!(st::AdaptiveMaxwellMultirate, path::AbstractString)
    return _restore_checkpoint_state!(st, load_run(path).state)
end
