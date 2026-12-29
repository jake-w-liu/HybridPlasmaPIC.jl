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

function _empic_receiver_increment(config, before, incident, elapsed)
    # Cool only the opening inventory. An empty receiver cannot build
    # credit against future absorption, even if no kick was due.
    opening = _empic_receiver_energy(before)
    released = min(opening, config.cooling_power * elapsed)
    available = config.capacity - (opening - released)
    energy = min(available, config.fraction * incident.energy)
    share = iszero(energy) ? zero(energy) : energy / incident.energy
    absorbed = (energy = energy, momentum = map(p -> share * p, incident.momentum))
    return (; absorbed, released)
end

function _empic_receiver_add(before, increment)
    return (
        absorbed = _add_empic_radiation(before.absorbed, increment.absorbed),
        released = before.released + increment.released,
    )
end

function _empic_receiver_advance(config, before, incident, elapsed)
    increment = _empic_receiver_increment(config, before, incident, elapsed)
    return _empic_receiver_add(before, increment)
end

function _empic_receiver_macro_clock(st)
    schedule = _empic_collection(st.inner).schedule
    return schedule isa Union{_EMPICEventSchedule,_EMPICCoupledSchedule}
end

function _empic_receiver_elapsed(st, full, fast)
    _empic_receiver_macro_clock(st) && return _exact_rational(full)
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

# After two intervals, lost collection and a partially empty receiver
# require the first interval to have saturated. If the second did not
# drain it, the cooling gives the second duration exactly.
function _empic_receiver_two_durations(st, phase, second)
    T = typeof(st.dt)
    first = phase.exact_before - second
    if _empic_receiver_macro_clock(st)
        return _empic_valid_macro_sum(first, 1, T) && _empic_valid_macro_sum(second, 1, T)
    end
    n = st.n_sub
    a = _radiating_prior_fast(first / n, T, n)
    b = _radiating_prior_fast(second / n, T, n)
    (a === nothing || b === nothing) && return false
    opening = _fixed_step_replayed_time(a, n)
    return _fixed_step_replayed_time(b, n, opening) == phase.public_before
end

# A positive sum of k represented durations fits in k windows of p
# consecutive binary digits. Add terms in order of increasing low bit.
# A disjoint term starts a new block. An overlapping term extends the
# current block by at most p bits, including a possible carry. Covering
# from each lowest remaining bit therefore gives a lower bound on k.
function _empic_receiver_min_intervals(sum_fast, ::Type{T}, n) where {T}
    bits = numerator(sum_fast)
    count = 0
    while !iszero(bits)
        bits >>= trailing_zeros(bits) + precision(T)
        count += 1
    end
    # A rounded division by n can skip an otherwise representable value.
    count == 1 && _radiating_prior_fast(sum_fast, T, n) === nothing && return 2
    return count
end

function _empic_receiver_dry_time(st, phase, dry, elapsed, step)
    st.variable_dt || return isinteger(dry / elapsed)
    n = _empic_receiver_macro_clock(st) ? 1 : st.n_sub
    T = typeof(st.dt)
    wet = (phase.exact_before - dry) / n
    dry /= n
    _empic_valid_interval_sum(dry, T) && _empic_valid_interval_sum(wet, T) || return false
    return _empic_receiver_min_intervals(dry, T, n) + _empic_receiver_min_intervals(wet, T, n) <=
           step - 1
end

# The opening calendar records the last kick of every active row. No
# radiation can arrive in a later completed interval. Return true when
# the whole prior collection came from the first macro interval.
function _empic_receiver_calendar(
    st,
    config,
    event,
    before,
    step,
    demand,
    elapsed,
    first_duration,
    populations = nothing,
)
    (step <= 2 || event === nothing || iszero(demand)) && return false
    last = zero(_EMPICRadiationQ)
    for i in eachindex(st.coefficients)
        _empic_radiation_emitter(st, i, populations) &&
            (last = max(last, event.report.initial.last[i]))
    end
    power = config.cooling_power
    stored = _empic_receiver_energy(before)
    available = min(config.capacity, demand)
    if st.variable_dt
        if !iszero(last)
            # Two earlier intervals can reveal the first boundary even
            # on a variable clock. A kick at the boundary belongs to step two.
            first_duration !== nothing && last < first_duration || return false
        elseif power > 0 && stored > 0
            # With no later deposit the inventory survived every cooling.
            # All but the first duration are therefore fixed in aggregate.
            dry = before.released / power
            T = typeof(st.dt)
            _empic_valid_macro_sum(event.report.start - dry, 1, T) &&
                _empic_valid_macro_sum(dry, step - 2, T) &&
                _empic_receiver_min_intervals(dry, T, 1) <= step - 2 ||
                throw(ArgumentError("radiation receiver cooling differs from its kick calendar"))
        end
    else
        # A kick exactly at a macro boundary belongs to the next interval.
        refills = fld(last, elapsed)
        dry_steps = step - 2 - refills
        remaining = max(0, available - dry_steps * power * elapsed)
        stored <= remaining && (last >= elapsed || stored == remaining) ||
            throw(ArgumentError("radiation receiver cooling differs from its kick calendar"))
        # If saturation lost part of the demand, a full receiver once
        # existed. Below the inventory left by the dry tail from a full
        # tank, that saturation must predate the last eligible interval.
        # Count its cooling too. A complete drain costs at least capacity.
        if stored < remaining && before.absorbed.energy < demand
            before.released >= min(config.capacity, (dry_steps + 1) * power * elapsed) ||
                throw(ArgumentError("radiation receiver cooling differs from its kick calendar"))
        end
        # Only cooling through the interval of the last possible kick
        # can make space for more collection. Later cooling may drain
        # the tank completely but cannot fund a refill.
        before.absorbed.energy <=
        config.capacity + refills * min(config.capacity, power * elapsed) ||
            throw(ArgumentError("radiation receiver collection differs from its kick calendar"))
        last < elapsed || return false
    end
    before.absorbed.energy == available ||
        throw(ArgumentError("radiation receiver collection differs from its kick calendar"))
    return true
end

# Staggered work and all represented durations are dyadic. Each heat
# or release is selected from an available balance, a fraction of the
# work, or a power times a duration. Addition, subtraction and selection
# cannot introduce an odd factor outside the three input denominators.
# A partial momentum share can have an arbitrary denominator.
function _empic_receiver_energy_units(config, total)
    heat, cooled = denominator(total.absorbed.energy), denominator(total.released)
    ispow2(heat) && ispow2(cooled) && return true
    scale = lcm(
        denominator(config.capacity),
        denominator(config.cooling_power),
        denominator(config.fraction),
    )
    return iszero(rem(scale, heat >> trailing_zeros(heat))) &&
           iszero(rem(scale, cooled >> trailing_zeros(cooled)))
end

function _validate_empic_receiver(
    st,
    history,
    ledger,
    step,
    full,
    fast,
    phase,
    event,
    populations = st.species,
)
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
        return history.before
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
    first_duration = nothing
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
        # cool a full receiver.
        if collected.energy < demand && _empic_receiver_energy(before) < config.capacity
            if !st.variable_dt
                before.released >= min(config.capacity, config.cooling_power * elapsed) ||
                    throw(ArgumentError("radiation receiver cooled too little after saturation"))
            elseif step == 3 && before.released < config.capacity
                second = before.released / config.cooling_power
                _empic_receiver_two_durations(st, phase, second) ||
                    throw(ArgumentError("radiation receiver cooling differs from its durations"))
                first_duration = phase.exact_before - second
            end
        end
    end
    # With positive cooling, a deposit before the last opening interval
    # would have caused a positive release. With none released the entire
    # collection must come from a single interval, just as at step two.
    initial = _empic_receiver_calendar(
        st,
        config,
        event,
        before,
        step,
        demand,
        elapsed,
        first_duration,
        populations,
    )
    single = initial || step == 2 || (config.cooling_power > 0 && iszero(before.released))
    if !single && config.cooling_power > 0 && collected.energy == config.capacity < demand
        # Saturation used the entire cumulative collection. Any earlier
        # deposit would already have cooled, and later cooling would have
        # made room for any further positive incident energy.
        single = true
        if step > 3 && before.released < config.capacity
            dry = before.released / config.cooling_power
            _empic_receiver_dry_time(st, phase, dry, elapsed, step) ||
                throw(ArgumentError("radiation receiver cooling differs from its durations"))
        end
    end
    if collected.energy == demand || single
        share = collected.energy == demand ? config.fraction : collected.energy / incident.energy
        collected.momentum == map(p -> share * p, incident.momentum) ||
            throw(ArgumentError("radiation receiver momentum differs from the incident share"))
    end
    # The full-time solver can integrate non-dyadic stage work.
    _empic_collection(st.inner).schedule isa _EMPICCoupledSchedule ||
        _empic_receiver_energy_units(config, before) ||
        throw(ArgumentError("radiation receiver totals cannot arise from the configured rates"))
    # Reuse the verified transfer in the receipt. Subtracting two long
    # momentum histories would repeat a large rational reduction.
    increment = _empic_receiver_increment(config, before, ledger.last, elapsed)
    history.after == _empic_receiver_add(before, increment) ||
        throw(ArgumentError("radiation receiver latest cooling and absorption do not replay"))
    return increment
end

function _empic_receiver_receipt(config, history, ledger, increment)
    after = history.after
    absorbed = increment.absorbed
    last = (;
        absorbed,
        escaped = _empic_radiation_difference(ledger.last, absorbed),
        released = increment.released,
    )
    total = (
        absorbed = after.absorbed,
        escaped = _empic_radiation_difference(ledger.total, after.absorbed),
        released = after.released,
    )
    return (; config, stored_energy = _empic_receiver_energy(after), last, total)
end

function _radiating_ledger_snapshot(st, increment)
    st.receiver === nothing && return deepcopy(st.ledger)
    history = st.receiver_history
    history === nothing && throw(ArgumentError("radiation receiver lacks its accepted inventory"))
    receiver = _empic_receiver_receipt(st.receiver, history, st.ledger, increment)
    return deepcopy((; st.ledger..., receiver))
end
