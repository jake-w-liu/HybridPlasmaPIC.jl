const _IonizingESCellExhaustRate{T} = Union{Nothing,_IonizingESQ,_AntennaLinearEnvelope{T}}

const _IonizingESCellExhaustPhase{T} = @NamedTuple{
    opening_time::T,
    opening_elapsed::_IonizingESQ,
    elapsed::_IonizingESQ,
    opening::Vector{_IonizingESQ},
    last::Vector{_IonizingESQ},
    total::Vector{_IonizingESQ},
}

mutable struct _IonizingESCellExhaust{T}
    const rates::Vector{_IonizingESCellExhaustRate{T}}
    phase::_IonizingESCellExhaustPhase{T}
end

function _ionizing_es_cell_exhaust(g::FourierGrid{D,T}, spec, rows) where {D,T}
    spec === nothing && return nothing
    ordered = _ionizing_es_cell_values(g, spec, length(rows), "neutral_cell_exhaust")
    rates = Vector{_IonizingESCellExhaustRate{T}}(undef, length(rows))
    for (j, rate) in enumerate(ordered)
        rates[j] = _ionizing_es_maxwell_exhaust(T, rate)
    end
    all(isnothing, rates) && return nothing
    z = zero(_IonizingESQ)
    phase = (
        opening_time = zero(T),
        opening_elapsed = z,
        elapsed = z,
        opening = [_exact_rational(row.inventory) for row in rows],
        last = fill(z, length(rows)),
        total = fill(z, length(rows)),
    )
    return _IonizingESCellExhaust{T}(rates, phase)
end

_ionizing_es_cell_exhaust_rate(::Nothing) = nothing
_ionizing_es_cell_exhaust_rate(rate) = _ionizing_es_maxwell_exhaust_rate(rate)

_ionizing_es_cell_exhaust_record(exhaust) = (
    rates = map(_ionizing_es_cell_exhaust_rate, exhaust.rates),
    policy = :post_reaction_integrated_frequency_drain_v1,
)

_ionizing_es_cell_removed(::Nothing) = nothing
_ionizing_es_cell_removed(exhaust::_IonizingESCellExhaust) = exhaust.phase.total

_ionizing_es_cell_weight(::Nothing, j) = zero(_IonizingESQ)
_ionizing_es_cell_weight(amounts, j) = amounts[j]

_ionizing_es_cell_drain(::Nothing, opening, closing, inventory) = zero(_IonizingESQ)
function _ionizing_es_cell_drain(rate, opening, closing, inventory)
    iszero(inventory) && return zero(_IonizingESQ)
    exposure = _ionizing_es_maxwell_exposure(rate, opening, closing)
    iszero(exposure) && return zero(_IonizingESQ)
    return inventory * (exposure / (1 + exposure))
end

function _ionizing_es_cell_exhaust_candidate(exhaust, time, dt, opening, reaction)
    earlier = exhaust.phase
    elapsed = earlier.elapsed + _exact_rational(dt)
    last = map(eachindex(opening)) do j
        inventory = opening[j] - _ionizing_es_cell_weight(reaction, j)
        inventory >= 0 || throw(ArgumentError("ionization exceeds cold cell inventory before drain"))
        return _ionizing_es_cell_drain(exhaust.rates[j], earlier.elapsed, elapsed, inventory)
    end
    return (;
        opening_time = time,
        opening_elapsed = earlier.elapsed,
        elapsed,
        opening,
        last,
        total = map(+, earlier.total, last),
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

function _ionizing_es_validate_cell_exhaust(
    phase,
    exhaust::_IonizingESCellExhaust{T},
    stock,
    history,
    time,
    step,
    dt,
) where {T}
    phase isa _IonizingESCellExhaustPhase{T} &&
        isfinite(phase.opening_elapsed) && isfinite(phase.elapsed) ||
        throw(ArgumentError("invalid ionizing ES cold cell exhaust phase"))
    # These exact value ledgers are copied separately from serialized
    # configuration. Their BigInt values may share storage internally.
    arrays = (phase.opening, phase.last, phase.total)
    for i in eachindex(arrays), j in 1:(i-1)
        !_particle_arrays_mightalias(arrays[i], arrays[j]) ||
            throw(ArgumentError("cold cell exhaust requires independent inventory arrays"))
    end
    if iszero(step)
        isequal(phase.opening_time, zero(T)) &&
            iszero(phase.opening_elapsed) && iszero(phase.elapsed) ||
            throw(ArgumentError("initial cold cell exhaust clock must be zero"))
    else
        _validated_step_clock(phase.opening_time, step - 1, dt) == (time, step) &&
            phase.elapsed - phase.opening_elapsed == _exact_rational(dt) &&
            (step != 1 || (isequal(phase.opening_time, zero(T)) && iszero(phase.opening_elapsed))) &&
            _ionizing_es_cell_elapsed_matches(phase.opening_elapsed, phase.opening_time, step - 1) &&
            _ionizing_es_cell_elapsed_matches(phase.elapsed, time, step) ||
            throw(ArgumentError("cold cell exhaust clock differs from the last accepted interval"))
    end
    length(phase.opening) == length(phase.last) == length(phase.total) == length(stock) ||
        throw(ArgumentError("cold cell exhaust witness differs from the configured grid"))
    for j in eachindex(exhaust.rates)
        all(array -> isfinite(array[j]), arrays) ||
            throw(ArgumentError("cold cell exhaust inventories must be finite"))
        previous = phase.total[j] - phase.last[j]
        opening_reaction = history.used[j] - history.last_used[j]
        initial = _exact_rational(stock[j].inventory)
        after_reaction = phase.opening[j] - history.last_used[j]
        rate = exhaust.rates[j]
        phase.opening[j] == initial - opening_reaction - previous &&
            0 <= phase.last[j] <= after_reaction && previous >= 0 &&
            (step > 1 || (iszero(previous) && iszero(opening_reaction))) &&
            (iszero(previous) || (
                rate !== nothing &&
                previous <= initial * _ionizing_es_maxwell_exposure(
                    rate, zero(_IonizingESQ), phase.opening_elapsed,
                )
            )) &&
            phase.last[j] ==
                _ionizing_es_cell_drain(rate, phase.opening_elapsed, phase.elapsed, after_reaction) ||
            throw(ArgumentError("cold cell exhaust witness differs from its reaction and stock balance"))
    end
    return phase.opening
end

function _ionizing_es_cell_exhaust_diagnostics(st, exhaust)
    phase = exhaust.phase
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
