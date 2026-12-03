# Nominal deadlines partition the common full-time solve. Every mobile
# population contributes its particle and current rows at both stages.
const _EMPIC1DNGPNominalCalendar = @NamedTuple{
    last::Vector{_EMPIC1DNGPQ},
    next::Vector{_EMPIC1DNGPQ},
}
const _EMPIC1DNGPNominalDecision{T} = @NamedTuple{
    species::Int,
    time::_EMPIC1DNGPQ,
    interval::T,
    deadline::_EMPIC1DNGPQ,
}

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

function _empic1d_ngp_nominal_validate(calendar, nominal, mobile, source)
    calendar isa _EMPIC1DNGPNominalCalendar &&
        length(calendar.last) == length(calendar.next) == length(nominal.interval) ==
        length(mobile) ||
        throw(ArgumentError("persistent NGP nominal calendar rows differ"))
    for i in eachindex(mobile)
        a, b = calendar.last[i], calendar.next[i]
        _ec_q(a) && _ec_q(b) ||
            throw(ArgumentError("persistent NGP nominal deadlines must be finite"))
        if !mobile[i] || iszero(source)
            iszero(a) && iszero(b) ||
                throw(ArgumentError("initial and fixed NGP nominal rows must have zero deadlines"))
        else
            H = _exact_rational(nominal.interval[i])
            0 <= a < source <= b && b - a == H && isinteger(a / H) ||
                throw(ArgumentError("persistent NGP nominal phase differs from its cadence"))
        end
    end
    return nothing
end

function _empic1d_ngp_nominal_prepare(::Type{T}, nominal, calendar, mobile, source) where {T}
    if nominal === nothing
        calendar === nothing ||
            throw(ArgumentError("NGP nominal calendar requires a represented species proposal"))
        return nothing, nothing
    end
    keys(nominal) == (:interval, :budget) && nominal.interval isa Tuple ||
        throw(ArgumentError("persistent NGP requires a closed nominal proposal"))
    checked = _empic1d_ngp_nominal_proposal(
        T, mobile, collect(nominal.interval), nominal.budget,
    )
    _ec_identical(checked, nominal) ||
        throw(ArgumentError("persistent NGP nominal proposal is not represented"))
    state = if calendar === nothing && iszero(source)
        _empic1d_ngp_nominal_seed(length(mobile))
    else
        _empic1d_ngp_nominal_validate(calendar, nominal, mobile, source)
        (last = copy(calendar.last), next = copy(calendar.next))
    end
    return state, _EMPIC1DNGPNominalDecision{T}[]
end

function _empic1d_ngp_nominal_budget(nominal, decisions, accepted)
    length(decisions) < nominal.budget - length(accepted) ||
        throw(ArgumentError("persistent NGP nominal decision/interval budget exhausted"))
    return nothing
end

function _empic1d_ngp_nominal_gap!(
    ::Nothing, nominal, decisions, accepted, mobile, start, source, finish, hint, meter,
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
