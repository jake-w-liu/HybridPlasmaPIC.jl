const _CollisionalHybridQ = Rational{BigInt}
# Exact (synchronous, carried) receipts of sum(m*w*|v|^2/2) changes made by the
# two-sided split. This is the same type as the EMPIC receipt, which is defined
# later in the include order.
const _CollisionalHybridWork = NTuple{2,_CollisionalHybridQ}
_zero_collisional_hybrid_work() = (zero(_CollisionalHybridQ), zero(_CollisionalHybridQ))
const _CollisionalHybridRun{T} = @NamedTuple{dt::T, count::Int}
const _CollisionalHybridInterval{T} = @NamedTuple{
    step::Int,
    opening::T,
    closing::T,
    previous_dt::T,
    dt::T,
    source_opening::_CollisionalHybridQ,
    source_closing::_CollisionalHybridQ,
    incoming_velocity_time::_CollisionalHybridQ,
    outgoing_velocity_time::_CollisionalHybridQ,
    backward_prime::T,
    field_kick::T,
}

mutable struct _CollisionalHybridIntervals{T}
    runs::Vector{_CollisionalHybridRun{T}}
    elapsed::_CollisionalHybridQ
    last::Union{Nothing,_CollisionalHybridInterval{T}}
end

_collisional_variable_intervals(::Type{T}) where {T} =
    _CollisionalHybridIntervals{T}(_CollisionalHybridRun{T}[], zero(_CollisionalHybridQ), nothing)

function _collisional_interval_mode()
    _boris_accuracy_mode() || throw(
        ArgumentError(
            "variable collisional hybrid clocks require nearest rounding and gradual underflow",
        ),
    )
    return nothing
end

function _collisional_interval_record(
    ::Type{T},
    opening,
    closing,
    step,
    previous,
    dt,
    source,
    direct::Bool,
) where {T<:Union{Float32,Float64}}
    start_time, end_time = opening::T, closing::T
    previous_dt, step_dt = previous::T, dt::T
    step_index, source_opening = step::Int, source::_CollisionalHybridQ
    Q = _exact_rational
    finish = source_opening + Q(step_dt)
    return _CollisionalHybridInterval{T}((
        step_index,
        start_time,
        end_time,
        previous_dt,
        step_dt,
        source_opening,
        finish,
        source_opening - Q(previous_dt) / 2,
        source_opening + Q(step_dt) / 2,
        step_index == 1 && !direct ? step_dt / 2 : zero(T),
        direct ? step_dt / 2 : (step_index == 1 ? step_dt : previous_dt / 2 + step_dt / 2),
    ))
end

_collisional_interval_candidate(::Nothing, inner, dt, clock, direct) = nothing
function _collisional_interval_candidate(
    history::_CollisionalHybridIntervals{T},
    inner,
    dt::T,
    clock,
    direct::Bool,
) where {T}
    closing, step = clock
    opening = inner.time[]
    closing > opening ||
        throw(ArgumentError("variable collisional hybrid public time cannot advance"))
    record = _collisional_interval_record(
        T,
        opening,
        closing,
        step,
        inner.last_dt[],
        dt,
        history.elapsed,
        direct,
    )
    runs = history.runs
    extend = !isempty(runs) && isequal(last(runs).dt, dt)
    count = extend ? Base.checked_add(last(runs).count, 1) : 1
    extend || sizehint!(runs, Base.checked_add(length(runs), 1); shrink = false)
    return (history = history, record = record, run = (dt = dt, count = count), extend = extend)
end

_collisional_interval_snapshot(::Nothing) = nothing
function _collisional_interval_snapshot(history::_CollisionalHybridIntervals)
    runs = history.runs
    return (
        runs = runs,
        count = length(runs),
        tail = isempty(runs) ? nothing : last(runs),
        elapsed = history.elapsed,
        last = history.last,
    )
end

_collisional_restore_intervals!(::Nothing, saved) = nothing
function _collisional_restore_intervals!(history::_CollisionalHybridIntervals, saved)
    saved isa NamedTuple || throw(
        ArgumentError("variable collisional hybrid rollback requires its opening interval history"),
    )
    runs = saved.runs
    resize!(runs, saved.count)
    saved.tail === nothing || (runs[end] = saved.tail)
    history.runs, history.elapsed, history.last = runs, saved.elapsed, saved.last
    return nothing
end

_collisional_reset_intervals!(::Nothing, empty_runs) = nothing
function _collisional_reset_intervals!(history::_CollisionalHybridIntervals, empty_runs)
    history.runs, history.elapsed, history.last = empty_runs, zero(_CollisionalHybridQ), nothing
    return nothing
end

_collisional_empty_intervals(::Nothing) = nothing
_collisional_empty_intervals(::_CollisionalHybridIntervals{T}) where {T} =
    _CollisionalHybridRun{T}[]

_collisional_publish_interval!(::Nothing) = nothing
function _collisional_publish_interval!(candidate)
    history = candidate.history
    if candidate.extend
        history.runs[end] = candidate.run
    else
        push!(history.runs, candidate.run)
    end
    history.elapsed, history.last = candidate.record.source_closing, candidate.record
    return nothing
end

function _validate_collisional_variable_boundary(
    history::_CollisionalHybridIntervals{T},
    clock,
    direct::Bool,
) where {T}
    time, step, dt = clock
    _validate_hybrid_clock_phase(time, step, dt)
    record = history.last
    if step == 0
        iszero(time) && iszero(history.elapsed) && record === nothing && isempty(history.runs) ||
            throw(
                ArgumentError("unadvanced variable collisional hybrid clock has interval history"),
            )
        return nothing
    end
    record isa _CollisionalHybridInterval{T} &&
        !isempty(history.runs) &&
        denominator(history.elapsed) > 0 &&
        denominator(record.source_opening) > 0 &&
        record.step == step &&
        isequal(record.closing, time) &&
        isequal(record.dt, dt) &&
        isequal(last(history.runs).dt, dt) &&
        0 < last(history.runs).count <= step &&
        record.source_closing == history.elapsed ||
        throw(ArgumentError("variable collisional hybrid boundary differs from its last interval"))
    previous =
        last(history.runs).count > 1 ? dt :
        (length(history.runs) > 1 ? history.runs[end-1].dt : zero(T))
    record.opening < time &&
        isequal(record.opening + dt, time) &&
        (
            (
                step == 1 &&
                iszero(record.opening) &&
                iszero(record.source_opening) &&
                iszero(previous)
            ) ||
            (step > 1 && previous > zero(T) && record.source_opening >= _exact_rational(previous))
        ) &&
        isequal(
            record,
            _collisional_interval_record(
                T,
                record.opening,
                time,
                step,
                previous,
                dt,
                record.source_opening,
                direct,
            ),
        ) || throw(ArgumentError("variable collisional hybrid source or midpoint phase differs"))
    return nothing
end
