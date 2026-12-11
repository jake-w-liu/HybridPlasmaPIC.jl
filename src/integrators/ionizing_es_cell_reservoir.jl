const _IonizingESCellRate{T} = Union{Nothing,_IonizingESQ,_AntennaLinearEnvelope{T}}

# The opening stock includes the interval supply. The last and total ledgers
# hold exhaust withdrawals; the accepted clock determines supply directly.
const _IonizingESCellReservoirPhase{T} = @NamedTuple{
    opening_time::T,
    opening_elapsed::_IonizingESQ,
    elapsed::_IonizingESQ,
    opening::Vector{_IonizingESQ},
    last::Vector{_IonizingESQ},
    total::Vector{_IonizingESQ},
}

mutable struct _IonizingESCellReservoir{T}
    const supply::Union{Nothing,Vector{_IonizingESCellRate{T}}}
    const exhaust::Union{Nothing,Vector{_IonizingESCellRate{T}}}
    phase::_IonizingESCellReservoirPhase{T}
end

function _ionizing_es_cell_rates(g::FourierGrid{D,T}, spec, count, owner) where {D,T}
    spec === nothing && return nothing
    ordered = _ionizing_es_cell_values(g, spec, count, owner)
    rates = Vector{_IonizingESCellRate{T}}(undef, count)
    for (j, rate) in enumerate(ordered)
        rates[j] = _ionizing_es_nonnegative_rate(T, rate, owner)
    end
    return all(isnothing, rates) ? nothing : rates
end

function _ionizing_es_cell_reservoir(g::FourierGrid{D,T}, rows, supply_spec, exhaust_spec) where {D,T}
    supply = _ionizing_es_cell_rates(g, supply_spec, length(rows), "neutral_cell_supply")
    exhaust = _ionizing_es_cell_rates(g, exhaust_spec, length(rows), "neutral_cell_exhaust")
    supply === nothing && exhaust === nothing && return nothing
    z = zero(_IonizingESQ)
    phase = (
        opening_time = zero(T),
        opening_elapsed = z,
        elapsed = z,
        opening = [_exact_rational(row.inventory) for row in rows],
        last = fill(z, length(rows)),
        total = fill(z, length(rows)),
    )
    return _IonizingESCellReservoir{T}(supply, exhaust, phase)
end

_ionizing_es_cell_rate_record(::Nothing) = nothing
_ionizing_es_cell_rate_record(rate) = _ionizing_es_maxwell_exhaust_rate(rate)

_ionizing_es_cell_exhaust_record(::Nothing) = nothing
_ionizing_es_cell_exhaust_record(rates) = (
    rates = map(_ionizing_es_cell_rate_record, rates),
    policy = :post_reaction_integrated_frequency_drain_v1,
)

_ionizing_es_cell_supply_record(rates) = (
    rates = map(_ionizing_es_cell_rate_record, rates),
    policy = :integrated_supply_before_post_drift_ionization_v1,
)

_ionizing_es_cell_rate(::Nothing, j) = nothing
_ionizing_es_cell_rate(rates, j) = rates[j]

_ionizing_es_cell_integral(::Nothing, opening, closing) = zero(_IonizingESQ)
_ionizing_es_cell_integral(rate, opening, closing) =
    _ionizing_es_maxwell_exposure(rate, opening, closing)

function _ionizing_es_cell_available(phase, last_reaction, j)
    return phase.opening[j] - last_reaction[j] - phase.last[j]
end

function _ionizing_es_cell_opening(reservoir, last_reaction, elapsed)
    phase = reservoir.phase
    return map(eachindex(phase.opening)) do j
        available = _ionizing_es_cell_available(phase, last_reaction, j)
        available >= 0 || throw(ArgumentError("accepted cold cell stock must be nonnegative"))
        rate = _ionizing_es_cell_rate(reservoir.supply, j)
        rate === nothing && return available
        return available + _ionizing_es_cell_integral(rate, phase.elapsed, elapsed)
    end
end

_ionizing_es_cell_weight(::Nothing, j) = zero(_IonizingESQ)
_ionizing_es_cell_weight(amounts, j) = amounts[j]

_ionizing_es_cell_drain(::Nothing, opening, closing, inventory) = zero(_IonizingESQ)
function _ionizing_es_cell_drain(rate, opening, closing, inventory)
    iszero(inventory) && return zero(_IonizingESQ)
    exposure = _ionizing_es_maxwell_exposure(rate, opening, closing)
    iszero(exposure) && return zero(_IonizingESQ)
    return inventory * (exposure / (1 + exposure))
end

function _ionizing_es_cell_reservoir_candidate(reservoir, time, elapsed, opening, reaction)
    earlier = reservoir.phase
    last, total = if reservoir.exhaust === nothing
        earlier.last, earlier.total
    else
        withdrawn = map(eachindex(opening)) do j
            inventory = opening[j] - _ionizing_es_cell_weight(reaction, j)
            inventory >= 0 || throw(ArgumentError("ionization exceeds cold cell inventory before drain"))
            return _ionizing_es_cell_drain(reservoir.exhaust[j], earlier.elapsed, elapsed, inventory)
        end
        withdrawn, map(+, earlier.total, withdrawn)
    end
    return (;
        opening_time = time,
        opening_elapsed = earlier.elapsed,
        elapsed,
        opening,
        last,
        total,
    )
end

# A sum of represented durations is dyadic. Each rounded public clock
# addition differs from its exact sum by at most the final predecessor gap.
function _ionizing_es_cell_elapsed_matches(elapsed, time::T, step) where {T}
    qtime = _exact_rational(time)
    bound = step * (qtime - _exact_rational(prevfloat(time)))
    return ispow2(denominator(elapsed)) && elapsed >= step * _exact_rational(2floatmin(T)) &&
           abs(elapsed - qtime) <= bound
end

function _ionizing_es_validate_cell_reservoir(
    phase,
    reservoir::_IonizingESCellReservoir{T},
    stock,
    history,
    time,
    step,
    dt,
) where {T}
    phase isa _IonizingESCellReservoirPhase{T} &&
        isfinite(phase.opening_elapsed) && isfinite(phase.elapsed) ||
        throw(ArgumentError("invalid ionizing ES cold cell reservoir phase"))
    # These exact value ledgers are copied separately from serialized
    # configuration. Their BigInt values may share storage internally.
    arrays = (phase.opening, phase.last, phase.total)
    for i in eachindex(arrays), j in 1:(i-1)
        !_particle_arrays_mightalias(arrays[i], arrays[j]) ||
            throw(ArgumentError("cold cell reservoir requires independent inventory arrays"))
    end
    if iszero(step)
        isequal(phase.opening_time, zero(T)) &&
            iszero(phase.opening_elapsed) && iszero(phase.elapsed) ||
            throw(ArgumentError("initial cold cell reservoir clock must be zero"))
    else
        _validated_step_clock(phase.opening_time, step - 1, dt) == (time, step) &&
            phase.elapsed - phase.opening_elapsed == _exact_rational(dt) &&
            (step != 1 || (isequal(phase.opening_time, zero(T)) && iszero(phase.opening_elapsed))) &&
            _ionizing_es_cell_elapsed_matches(phase.opening_elapsed, phase.opening_time, step - 1) &&
            _ionizing_es_cell_elapsed_matches(phase.elapsed, time, step) ||
            throw(ArgumentError("cold cell reservoir clock differs from the last accepted interval"))
    end
    length(phase.opening) == length(phase.last) == length(phase.total) == length(stock) ||
        throw(ArgumentError("cold cell reservoir witness differs from the configured grid"))
    for j in eachindex(phase.opening)
        all(array -> isfinite(array[j]), arrays) ||
            throw(ArgumentError("cold cell reservoir inventories must be finite"))
        previous = phase.total[j] - phase.last[j]
        opening_reaction = history.used[j] - history.last_used[j]
        initial = _exact_rational(stock[j].inventory)
        supply_rate = _ionizing_es_cell_rate(reservoir.supply, j)
        exhaust_rate = _ionizing_es_cell_rate(reservoir.exhaust, j)
        prior_supply = _ionizing_es_cell_integral(supply_rate, zero(_IonizingESQ), phase.opening_elapsed)
        latest_supply = _ionizing_es_cell_integral(supply_rate, phase.opening_elapsed, phase.elapsed)
        before_supply = initial + prior_supply - opening_reaction - previous
        after_reaction = phase.opening[j] - history.last_used[j]
        before_supply >= 0 && phase.opening[j] == before_supply + latest_supply &&
            0 <= phase.last[j] <= after_reaction && previous >= 0 &&
            (step > 1 || (iszero(previous) && iszero(opening_reaction))) &&
            (iszero(previous) || (
                exhaust_rate !== nothing &&
                previous <= (initial + prior_supply) * _ionizing_es_maxwell_exposure(
                    exhaust_rate, zero(_IonizingESQ), phase.opening_elapsed,
                )
            )) &&
            phase.last[j] ==
                _ionizing_es_cell_drain(exhaust_rate, phase.opening_elapsed, phase.elapsed, after_reaction) ||
            throw(ArgumentError("cold cell reservoir witness differs from its reaction and stock balance"))
    end
    return phase.opening
end

function _ionizing_es_cell_exhaust_diagnostics(st, phase)
    receipt(weights) = (
        removed_weight = copy(weights),
        removed = _ionizing_es_stream_bulk(st, weights),
    )
    return (
        opening_elapsed = phase.opening_elapsed,
        elapsed = phase.elapsed,
        last = receipt(phase.last),
        total = receipt(phase.total),
    )
end

function _ionizing_es_cell_supply_diagnostics(st, reservoir)
    phase = reservoir.phase
    function receipt(opening)
        weights = map(reservoir.supply) do rate
            return _ionizing_es_cell_integral(rate, opening, phase.elapsed)
        end
        return (added_weight = weights, added = _ionizing_es_stream_bulk(st, weights))
    end
    return (
        opening_elapsed = phase.opening_elapsed,
        elapsed = phase.elapsed,
        last = receipt(phase.opening_elapsed),
        total = receipt(zero(_IonizingESQ)),
    )
end
