function _amr_require_synchronized(st)
    st._pending === nothing ||
        throw(ArgumentError("finish or discard pending Maxwell subcycles first"))
    return nothing
end

# Keep each level's two half kicks distinct at a finest-step boundary.
# Adjacent halves have the same magnetic input. Their exact sum agrees
# with the combined full kick in the uninterrupted recursive split.
function _amr_maxwell_range!(st, displacement, flux, first, last)
    field, levels, partition = st._field, st._levels, st._partition
    z = zero(_CompositeQ)
    scratch = partition === nothing ? (fill(z, length(flux)), fill(z, 3), fill(z, 3)) : nothing
    fast = _exact_rational(st._fast_dt)
    for k = first:last
        for band in levels
            stride = st._substeps ÷ band.subdivisions
            iszero(rem(k - 1, stride)) || continue
            _amr_maxwell_kick!(
                field,
                displacement,
                flux,
                band,
                scratch,
                fast * stride / 2,
                partition,
            )
        end
        _amr_maxwell_drift!(field, displacement, flux, fast, partition)
        for band in Iterators.reverse(levels)
            stride = st._substeps ÷ band.subdivisions
            iszero(rem(k, stride)) || continue
            _amr_maxwell_kick!(
                field,
                displacement,
                flux,
                band,
                scratch,
                fast * stride / 2,
                partition,
            )
        end
    end
    return nothing
end

function _amr_maxwell_partial!(st, intervals, current)
    field, partition = st._field, st._partition
    clock = _amr_maxwell_clock(st)
    _amv_duration(field, st.dt)
    pending = st._pending
    completed = pending === nothing ? 0 : pending.completed
    !(intervals isa Bool) && 1 <= intervals <= st._substeps - completed ||
        throw(ArgumentError("invalid count of remaining adaptive Maxwell subcycles"))
    stop = completed + Int(intervals)
    next = Base.checked_add(field.step, st._substeps)
    time = _fixed_step_replayed_time(st._fast_dt, st._substeps, field.time)
    st._hierarchy_changes === nothing ||
        _amr_maxwell_segment_clock(clock, st._fast_dt, st._substeps, 1)
    e, b = _amv_fields(field, field.electric, field.magnetic)
    opening = _amr_maxwell_displacement(field, e, partition)
    if pending === nothing
        transition = deepcopy(_amr_maxwell_source_transition(st, current))
        displacement, flux = copy(opening), copy(b)
        opening_work = zero(_CompositeQ)
        source_work = st._source === nothing ? zero(_CompositeQ) : st._source.total_work
        _amr_maxwell_energy(field, e, b) == _amr_maxwell_energy_ledger(st) - source_work || throw(
            ArgumentError("adaptive Maxwell pending macro has an incompatible opening energy"),
        )
    else
        current === nothing ||
            throw(ArgumentError("a pending Maxwell macro already owns its current transition"))
        isequal(e, pending.opening_e) && isequal(b, pending.opening_b) ||
            throw(ArgumentError("synchronized Maxwell cochains changed during a pending macro"))
        transition = pending.transition
        transition === nothing ||
            isequal(st._source.charge, transition.opening) ||
            throw(ArgumentError("prescribed charge changed during a pending Maxwell macro"))
        displacement, flux = copy(pending.displacement), copy(pending.flux)
        opening_work = pending.opening_work
    end
    half =
        transition === nothing || transition.impulse === nothing ? nothing : transition.impulse / 2
    if pending === nothing && half !== nothing
        _, opening_work = _amr_maxwell_current_kick!(field, displacement, e, half, partition)
    end
    _amr_maxwell_range!(st, displacement, flux, completed + 1, stop)
    if stop < st._substeps
        st._pending = _AMRMaxwellPending(stop, e, b, displacement, flux, transition, opening_work)
        return st
    end
    candidate = _amr_maxwell_finish(
        field,
        e,
        b,
        opening,
        displacement,
        flux,
        transition,
        opening_work,
        half,
        partition,
    )
    _amr_maxwell_commit!(st, candidate, transition, time, next)
    st._pending = nothing
    return st
end

"""
    advance_maxwell_subcycles!(st::AdaptiveMaxwellMultirate, intervals=1, current=nothing)

Advance a positive number of finest intervals within one macro. Supply the
optional prescribed current only on the first call. Until the final interval,
the synchronized fields, charge and work remain at the opening phase. Raw
and archived checkpoints also retain the exact pending cochains and cursor.
"""
function advance_maxwell_subcycles!(
    st::AdaptiveMaxwellMultirate,
    intervals::Integer = 1,
    current::Union{Nothing,AdaptiveYeeCurrent} = nothing,
)
    _amr_maxwell_acquire(st)
    try
        return _amr_maxwell_partial!(st, intervals, current)
    finally
        _amr_maxwell_release(st)
    end
end

"""Abandon an unfinished Maxwell split without changing its synchronized opening state."""
function discard_maxwell_subcycles!(st::AdaptiveMaxwellMultirate)
    _amr_maxwell_acquire(st)
    try
        st._pending = nothing
        return st
    finally
        _amr_maxwell_release(st)
    end
end
