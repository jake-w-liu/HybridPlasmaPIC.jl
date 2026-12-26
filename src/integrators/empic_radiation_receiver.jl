# Passive, stationary calorimeter. The mechanical drag law supplies the
# incident four-component transfer. The mount takes absorbed momentum and
# the thermal outlet carries energy only. All values are in model units.
const _EMPICReceiver = @NamedTuple{
    fraction::_EMPICRadiationQ,
    capacity::_EMPICRadiationQ,
    cooling_power::_EMPICRadiationQ,
}
const _EMPICReceiverTotal =
    @NamedTuple{absorbed::_EMPICRadiationTransfer, released::_EMPICRadiationQ}
const _EMPICReceiverHistory = @NamedTuple{before::_EMPICReceiverTotal, after::_EMPICReceiverTotal}

_empic_receiver(::Nothing) = nothing
function _empic_receiver(spec)
    spec isa NamedTuple &&
        haskey(spec, :capacity) &&
        all(k -> k in (:fraction, :capacity, :cooling_power), keys(spec)) || throw(
        ArgumentError("radiation_receiver needs capacity and optional fraction and cooling_power"),
    )
    quantity = _antenna_reservoir_quantity
    capacity = quantity(spec.capacity, "radiation receiver capacity")
    fraction = quantity(get(spec, :fraction, 1), "radiation receiver fraction")
    fraction <= 1 || throw(ArgumentError("radiation receiver fraction must be at most one"))
    cooling_power = quantity(get(spec, :cooling_power, 0), "radiation receiver cooling power")
    return deepcopy((; fraction, capacity, cooling_power))
end

_empty_empic_receiver(::Nothing) = nothing
function _empty_empic_receiver(::_EMPICReceiver)
    initial = (absorbed = _empty_empic_radiation_transfer(), released = zero(_EMPICRadiationQ))
    return (before = initial, after = initial)
end

_empic_receiver_energy(total) = total.absorbed.energy - total.released
_empic_radiation_difference(a, b) =
    (energy = a.energy - b.energy, momentum = map(-, a.momentum, b.momentum))

function _empic_receiver_advance(config, before, incident, elapsed)
    # Cool only the opening inventory. An empty receiver cannot build
    # credit against future absorption, even if no kick was due.
    opening = _empic_receiver_energy(before)
    released = min(opening, config.cooling_power * elapsed)
    available = config.capacity - (opening - released)
    energy = min(available, config.fraction * incident.energy)
    share = iszero(energy) ? zero(energy) : energy / incident.energy
    absorbed = (energy = energy, momentum = map(p -> share * p, incident.momentum))
    return (
        absorbed = _add_empic_radiation(before.absorbed, absorbed),
        released = before.released + released,
    )
end

function _empic_receiver_elapsed(st, full, fast)
    schedule = _empic_collection(st.inner).schedule
    schedule isa Union{_EMPICEventSchedule,_EMPICCoupledSchedule} && return _exact_rational(full)
    return st.n_sub * _exact_rational(fast)
end

function _empic_receiver_trial(st, ledger, full, fast)
    config = st.receiver
    config === nothing && return nothing
    history = st.receiver_history
    history === nothing && throw(ArgumentError("radiation receiver lacks its opening inventory"))
    before = history.after
    elapsed = _empic_receiver_elapsed(st, full, fast)
    after = _empic_receiver_advance(config, before, ledger.last, elapsed)
    return (; before, after)
end

function _validate_empic_receiver(st, history, ledger, step, full, fast, phase)
    config = st.receiver
    if config === nothing
        history === nothing || throw(ArgumentError("unexpected radiation receiver history"))
        return nothing
    end
    config isa _EMPICReceiver || throw(ArgumentError("invalid radiation receiver configuration"))
    history isa _EMPICReceiverHistory ||
        throw(ArgumentError("radiation receiver needs exact opening and closing inventories"))
    if iszero(step)
        history == _empty_empic_receiver(config) ||
            throw(ArgumentError("initial radiation receiver must be empty"))
        return nothing
    end
    before = history.before
    incident = _empic_radiation_difference(ledger.total, ledger.last)
    collected = before.absorbed
    demand = config.fraction * incident.energy
    all(q -> denominator(q) > 0, (collected.energy, collected.momentum..., before.released)) &&
        0 <= before.released <= collected.energy <= demand &&
        min(config.capacity, demand) <= collected.energy &&
        0 <= _empic_receiver_energy(before) <= config.capacity &&
        (!iszero(collected.energy) || all(iszero, collected.momentum)) &&
        (step > 1 || before == _empty_empic_receiver(config).before) ||
        throw(ArgumentError("radiation receiver opening inventory is inconsistent"))
    elapsed = _empic_receiver_elapsed(st, full, fast)
    if step <= 2 || iszero(config.cooling_power)
        iszero(before.released) && collected.energy == min(config.capacity, demand) || throw(
            ArgumentError("uncooled radiation receiver energy differs from the integrated loss"),
        )
    else
        # The first interval starts empty. Each later interval can cool at most
        # one full receiver. With variable steps the first duration is unknown
        # but strictly positive, so the entire opening clock is a strict bound.
        prior = step - 2
        possible = if st.variable_dt
            before.released <= prior * config.capacity &&
                before.released < config.cooling_power * phase.exact_before
        else
            before.released <= prior * min(config.capacity, config.cooling_power * elapsed)
        end
        possible || throw(ArgumentError("radiation receiver exceeds prior cooling budget"))
        # Lost collection implies a previous interval ended at capacity.
        # To be below capacity now, at least one later interval had to
        # cool a full receiver. Only a fixed clock gives its exact duration.
        if !st.variable_dt &&
           collected.energy < demand &&
           _empic_receiver_energy(before) < config.capacity
            before.released >= min(config.capacity, config.cooling_power * elapsed) ||
                throw(ArgumentError("radiation receiver cooled too little after saturation"))
        end
    end
    # With positive cooling, a deposit before the last opening interval
    # would have caused a positive release. With none released the entire
    # collection must come from a single interval, just as at step two.
    single = step == 2 || (config.cooling_power > 0 && iszero(before.released))
    if collected.energy == demand || single
        share = collected.energy == demand ? config.fraction : collected.energy / incident.energy
        collected.momentum == map(p -> share * p, incident.momentum) ||
            throw(ArgumentError("radiation receiver momentum differs from the incident share"))
    end
    history.after == _empic_receiver_advance(config, before, ledger.last, elapsed) ||
        throw(ArgumentError("radiation receiver latest cooling and absorption do not replay"))
    return nothing
end

function _empic_receiver_receipt(config, history, ledger)
    before, after = history.before, history.after
    absorbed = _empic_radiation_difference(after.absorbed, before.absorbed)
    last = (;
        absorbed,
        escaped = _empic_radiation_difference(ledger.last, absorbed),
        released = after.released - before.released,
    )
    total = (
        absorbed = after.absorbed,
        escaped = _empic_radiation_difference(ledger.total, after.absorbed),
        released = after.released,
    )
    return (; config, stored_energy = _empic_receiver_energy(after), last, total)
end

function _radiating_ledger_snapshot(st)
    st.receiver === nothing && return deepcopy(st.ledger)
    history = st.receiver_history
    history === nothing && throw(ArgumentError("radiation receiver lacks its accepted inventory"))
    receiver = _empic_receiver_receipt(st.receiver, history, st.ledger)
    return deepcopy((; st.ledger..., receiver))
end
