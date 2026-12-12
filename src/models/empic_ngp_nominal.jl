# Nominal deadlines partition the common full-time solve. Every mobile
# population contributes its particle and current rows at both stages.
const _EMPIC1DNGPNominalCalendar =
    @NamedTuple{last::Vector{_EMPIC1DNGPQ}, next::Vector{_EMPIC1DNGPQ}}
const _EMPIC1DNGPNominalDecision{T} =
    @NamedTuple{species::Int, time::_EMPIC1DNGPQ, interval::T, deadline::_EMPIC1DNGPQ}

function _empic1d_ngp_nominal_proposal(::Type{T}, mobile, species_dt, event_budget) where {T}
    if species_dt === nothing
        event_budget === nothing ||
            throw(ArgumentError("persistent NGP event_budget requires nominal species_dt"))
        return nothing
    end
    proposal = _empic_event_proposal(mobile, species_dt, nothing, nothing, nothing, event_budget, T)
    return (interval = Tuple(proposal.cap), budget = proposal.budget)
end

function _empic1d_ngp_nominal_seed(count)
    z = zero(_EMPIC1DNGPQ)
    return (last = fill(z, count), next = fill(z, count))
end

function _empic1d_ngp_nominal_check_minimum(nominal, mobile, minimum)
    all(i -> !mobile[i] || nominal.interval[i] >= minimum, eachindex(mobile)) ||
        throw(ArgumentError("persistent NGP species_dt is below the minimum shared interval"))
    return nothing
end

function _empic1d_ngp_nominal_check_proposal(::Type{T}, nominal, mobile, minimum) where {T}
    nominal isa NamedTuple && keys(nominal) == (:interval, :budget) && nominal.interval isa Tuple ||
        throw(ArgumentError("persistent NGP requires a closed nominal proposal"))
    checked = _empic1d_ngp_nominal_proposal(T, mobile, collect(nominal.interval), nominal.budget)
    _ec_identical(checked, nominal) ||
        throw(ArgumentError("persistent NGP nominal proposal is not represented"))
    _empic1d_ngp_nominal_check_minimum(nominal, mobile, minimum)
    return nothing
end

function _empic1d_ngp_nominal_quantum(::Type{T}, value, control) where {T}
    value === nothing && return nothing
    value isa Real || throw(ArgumentError("adaptive NGP nominal quantum must be real"))
    quantum = _require_finite_positive_real("adaptive NGP nominal quantum", value, T)
    value == quantum && control.h_min <= quantum <= control.h_max && frexp(quantum)[1] == T(0.5) ||
        throw(
            ArgumentError(
                "adaptive NGP nominal quantum must be an exact power of two within h_min and h_max",
            ),
        )
    return quantum
end

function _empic1d_ngp_nominal_check_lattice(clock, calendar, quantum)
    tick = _exact_rational(quantum)
    isinteger(clock.source_time / tick) &&
        isinteger(_exact_rational(clock.last_dt) / tick) &&
        all(t -> isinteger(t / tick), calendar.last) &&
        all(t -> isinteger(t / tick), calendar.next) || throw(
        ArgumentError(
            "adaptive NGP macro duration and nominal deadlines must lie on their exact quantum",
        ),
    )
    return nothing
end

function _empic1d_ngp_nominal_sample(nominal, mobile, hint::T, quantum::T) where {T}
    nominal isa NamedTuple{(:interval, :budget)} ||
        throw(ArgumentError("adaptive NGP requires nominal interval caps"))
    tick = _exact_rational(quantum)
    cap = _exact_rational(max(hint, quantum))
    interval = ntuple(length(mobile)) do i
        mobile[i] || return zero(T)
        ticks = min(cap, _exact_rational(nominal.interval[i]::T)) / tick
        exact = floor(BigInt, ticks) * tick
        stored = _from_exact(T, exact)
        stored >= quantum && _exact_rational(stored) == exact ||
            throw(ArgumentError("adaptive NGP sampled a nonrepresentable nominal interval"))
        return stored
    end
    return (interval = interval, budget = nominal.budget)
end

function _empic1d_ngp_nominal_validate(
    ::Type{T},
    calendar,
    nominal,
    mobile,
    source,
    minimum;
    pending = nothing,
) where {T}
    nominal isa NamedTuple{(:interval, :budget)} &&
        calendar isa _EMPIC1DNGPNominalCalendar &&
        length(calendar.last) == length(calendar.next) == length(nominal.interval) == length(mobile) ||
        throw(ArgumentError("persistent NGP nominal calendar rows differ"))
    fixed = pending === nothing
    fixed ||
        (pending isa Tuple && length(pending) == length(mobile)) ||
        throw(ArgumentError("persistent NGP pending interval rows differ"))
    for i in eachindex(mobile)
        a, b = calendar.last[i], calendar.next[i]
        _ec_q(a) && _ec_q(b) ||
            throw(ArgumentError("persistent NGP nominal deadlines must be finite"))
        if !mobile[i] || iszero(source)
            iszero(a) && iszero(b) && (fixed || isequal(pending[i], zero(T))) ||
                throw(ArgumentError("initial or immobile NGP rows require zero calendar entries"))
        else
            interval = fixed ? nominal.interval[i] : pending[i]
            interval isa T && isfinite(interval) && interval >= minimum || throw(
                ArgumentError(
                    "persistent NGP pending interval differs from the represented bounds",
                ),
            )
            H = _exact_rational(interval)
            0 <= a < source <= b && b - a == H && (!fixed || isinteger(a / H)) || throw(
                ArgumentError("persistent NGP nominal phase differs from its pending interval"),
            )
        end
    end
    return nothing
end

function _empic1d_ngp_nominal_prepare(
    ::Type{T},
    nominal,
    calendar,
    mobile,
    source,
    minimum,
    pending,
) where {T}
    if nominal === nothing
        calendar === nothing && pending === nothing ||
            throw(ArgumentError("NGP nominal calendar requires a represented species proposal"))
        return nothing, nothing
    end
    _empic1d_ngp_nominal_check_proposal(T, nominal, mobile, minimum)
    seed =
        calendar === nothing && iszero(source) ? _empic1d_ngp_nominal_seed(length(mobile)) :
        calendar
    _empic1d_ngp_nominal_validate(T, seed, nominal, mobile, source, minimum; pending)
    checked = seed::_EMPIC1DNGPNominalCalendar
    return (last = copy(checked.last), next = copy(checked.next)), _EMPIC1DNGPNominalDecision{T}[]
end

function _empic1d_ngp_nominal_pending(::Type{T}, pending, decisions) where {T}
    pending === nothing && return nothing
    decisions isa Vector{_EMPIC1DNGPNominalDecision{T}} ||
        throw(ArgumentError("pending NGP intervals require a nominal decision inventory"))
    intervals = T[pending...]
    for row in decisions
        intervals[row.species] = row.interval
    end
    return Tuple(intervals)
end

function _empic1d_ngp_nominal_report(summary, decisions, pending, nominal)
    decisions === nothing && return summary
    result = merge(summary, (decisions = decisions,))
    return pending === nothing ? result : merge(result, (pending = pending, admission = nominal))
end

function _empic1d_ngp_nominal_budget(nominal, decisions::Vector, accepted)
    nominal isa NamedTuple{(:interval, :budget)} ||
        throw(ArgumentError("persistent NGP nominal decision budget requires a proposal"))
    length(decisions) < nominal.budget - length(accepted) ||
        throw(ArgumentError("persistent NGP nominal decision/interval budget exhausted"))
    return nothing
end

function _empic1d_ngp_nominal_gap!(
    ::Nothing,
    nominal,
    decisions,
    accepted,
    mobile,
    start,
    source,
    finish,
    hint,
    meter,
)
    return min(_exact_rational(hint), finish - source)
end

function _empic1d_ngp_nominal_gap!(
    calendar::_EMPIC1DNGPNominalCalendar,
    nominal,
    decisions::Vector{_EMPIC1DNGPNominalDecision{T}},
    accepted,
    mobile,
    start,
    source,
    finish,
    hint::T,
    meter,
) where {T}
    nominal isa NamedTuple{(:interval, :budget)} ||
        throw(ArgumentError("persistent NGP nominal calendar requires a proposal"))
    for i in eachindex(mobile)
        mobile[i] || continue
        calendar.next[i] == source || continue
        interval = nominal.interval[i]::T
        deadline = source + _exact_rational(interval)
        _empic1d_ngp_nominal_budget(nominal, decisions, accepted)
        _ec_charge!(meter, :report_cells, 1)
        push!(decisions, (species = i, time = source, interval = interval, deadline = deadline))
        calendar.last[i], calendar.next[i] = source, deadline
    end
    edge, _ = _empic_event_next((time = start, next = calendar.next), mobile, source, finish, 1, 1)
    return min(_exact_rational(hint), edge - source)
end
