const _IONIZING_ES_IMPACT_FIELDS = (
    :impact_configuration,
    :impact_witnesses,
    :impact_batch_rng_before,
    :last_impact,
    :total_impact,
)
const _IMPACT_IONIZING_ES_CHECKPOINT_KEYS =
    (_MOVING_IONIZING_ES_CHECKPOINT_KEYS..., _IONIZING_ES_IMPACT_FIELDS...)
const _STREAM_IMPACT_IONIZING_ES_CHECKPOINT_KEYS =
    (_STREAM_IONIZING_ES_CHECKPOINT_KEYS..., _IONIZING_ES_IMPACT_FIELDS...)
const _IONIZING_ES_EXACT_IMPACT_RATE = :finite_mass_jacobi_exact_subnormal_rate_post_drift

function _ionizing_es_replay_impact_rng(
    saved,
    st::IonizingElectrostaticPIC{D,T},
    impact,
    electrons,
    witnesses,
    opening_rows,
    history,
) where {D,T}
    remaining = st.initial_neutral - (saved.total.neutral - saved.last.neutral)
    active =
        saved.step > 0 &&
        opening_rows > 0 &&
        remaining > 0 &&
        _ionizing_es_has_cross_section(st.cross_section)
    before = saved.impact_batch_rng_before
    exact_rate = saved.source_policy === _IONIZING_ES_EXACT_IMPACT_RATE
    if !active
        !exact_rate && before === nothing && isempty(witnesses) ||
            throw(ArgumentError("inactive impact recoil batch contains source RNG operands"))
        return Int[]
    end
    before isa Random.Xoshiro &&
        before !== saved.rng &&
        before !== st.rng &&
        before !== st.candidate_rng ||
        throw(ArgumentError("impact recoil requires a detached batch RNG operand"))
    _validate_collisional_rng(before)
    replay = deepcopy(before)
    rate, batch = if history === nothing
        _ionizing_es_target_rates(st, st.cross_section, remaining)
    else
        opening_used = map(-, history.used, history.last_used)
        scale, law = _ionizing_es_target_law(st, st.cross_section)
        zero(T), _ionizing_es_target_batch(st, scale, law, remaining, opening_used)
    end
    # Schema 15 used the represented density times area for the entire
    # batch. The alternate policy records when the new sampler kept an
    # inexactly represented subnormal product through the depth calculation.
    if exact_rate
        rate isa _IonizingESQ ||
            throw(ArgumentError("impact recoil expected a subnormal rate with lost digits"))
    elseif rate isa _IonizingESQ
        rate = _from_exact(T, rate)
    end
    frame = if batch isa _IonizationStreamBatch
        batch
    else
        _ionizing_es_single_target(st, batch === nothing ? impact.frame : batch, rate)
    end
    me, dt = st.factors[1][2], saved.inner.last_dt
    rows = Int[]
    sizehint!(rows, length(witnesses))
    # Births append in primary slot order. The source changes only the selected
    # original electron velocities. Recover them from their incoming witnesses.
    for p = 1:opening_rows
        next = length(rows) + 1
        witness = next <= length(witnesses) ? witnesses[next] : nothing
        selected, velocity = if witness !== nothing && witness.primary_id == electrons.id[p]
            all(isfinite, witness.incoming) ||
                throw(ArgumentError("impact recoil requires finite incoming velocities"))
            true, witness.incoming
        else
            false, ntuple(c -> electrons.v[c][p], 3)
        end
        result = _ionization_select_target!(frame, velocity, me, st.E_iz, rate, dt, replay, p)
        result == selected ||
            throw(ArgumentError("impact recoil selected primaries differ from RNG replay"))
        selected && push!(rows, p)
    end
    length(rows) == length(witnesses) ||
        throw(ArgumentError("impact recoil selected primaries differ from the opening inventory"))
    if history !== nothing
        batch isa _IonizationStreamBatch ||
            throw(ArgumentError("impact recoil stream replay requires an opening target batch"))
        first = saved.total.events - saved.last.events + 1
        batch.targets == view(history.targets, first:saved.total.events) ||
            throw(ArgumentError("impact recoil selected streams differ from RNG replay"))
    end
    for witness in witnesses
        isequal(
            _ionizing_es_impact_directions(replay, T),
            (witness.electron_direction, witness.ion_direction),
        ) || throw(ArgumentError("impact recoil Jacobi directions differ from RNG replay"))
    end
    all(k -> isequal(getfield(replay, k), getfield(saved.rng, k)), fieldnames(typeof(replay))) ||
        throw(ArgumentError("impact recoil final RNG differs from the batch replay"))
    return rows
end

function _ionizing_es_replay_impact(
    saved,
    st::IonizingElectrostaticPIC{D,T},
    impact::_IonizingESImpactRecoil{T},
    e,
    i,
    last_e,
    last_i,
    history,
) where {D,T}
    expected = _ionizing_es_impact_config(impact)
    typeof(saved.impact_configuration) === typeof(expected) &&
        isequal(saved.impact_configuration, expected) ||
        throw(ArgumentError("ionizing ES checkpoint finite-mass impact configuration differs"))
    witnesses = saved.impact_witnesses
    witnesses isa Vector{_IonizingESImpactWitness{T}} && length(witnesses) == saved.last.events ||
        throw(ArgumentError("latest impact recoil witnesses differ from the accepted birth count"))
    _ionizing_es_check_impact(saved.last_impact, saved.last.binding, saved.last.events)
    _ionizing_es_check_impact(saved.total_impact, saved.total.binding, saved.total.events)
    iszero(saved.total.events) ||
        _ionizing_es_has_cross_section(st.cross_section) ||
        throw(ArgumentError("disabled impact recoil cross section carries a birth history"))
    previous = _ionizing_es_impact_combine(-, saved.total_impact, saved.last_impact)
    _ionizing_es_check_impact(
        previous,
        saved.total.binding - saved.last.binding,
        saved.total.events - saved.last.events,
    )
    saved.total.birth_phase_energy - saved.last.birth_phase_energy >= -previous.kinetic_after ||
        throw(ArgumentError("impact recoil earlier birth work exceeds outgoing kinetic energy"))
    zero_value = zero(_IonizingESQ)
    cooling = _IonizingESCooling(
        zero_value,
        (zero_value, zero_value, zero_value),
        history === nothing ? nothing : zero_value,
    )
    newborn_energy = zero_value
    newborn_momentum = (zero_value, zero_value, zero_value)
    me, mi = st.factors[1][2], st.factors[2][2]
    Q = _exact_rational
    exchange = _ionizing_es_zero_impact()
    opening_rows = first(last_e) - 1
    primary_rows =
        _ionizing_es_replay_impact_rng(saved, st, impact, e, witnesses, opening_rows, history)
    previous_events = saved.total.events - saved.last.events
    outcomes = _IonizingESImpactOutcome{T}[]
    sizehint!(outcomes, length(witnesses))
    for (k, (row, witness, pe, pi)) in enumerate(zip(primary_rows, witnesses, last_e, last_i))
        weight = e.weight[pe]
        isequal(weight, e.weight[row]) &&
            isequal(weight, i.weight[pi]) &&
            all(d -> isequal(e.x[d][row], e.x[d][pe]), 1:D) || throw(
            ArgumentError("impact recoil primary and birth pair do not share weight and position"),
        )
        frame = if history === nothing
            impact.frame
        else
            target = history.targets[previous_events+k]
            drift = map(Q, st.neutral_streams[target].velocity)
            _ionizing_es_impact_frame(impact.frame, drift)
        end
        outcome, receipt = _ionizing_es_impact_outcome(frame, witness, me, mi, st.E_iz)
        isequal(outcome.primary, ntuple(c -> e.v[c][row], 3)) ||
            throw(ArgumentError("impact recoil primary velocity differs from original operands"))
        _record_ionization_cooling!(
            cooling,
            witness.incoming,
            outcome.primary,
            me,
            weight,
            frame.drift,
        )
        w = Q(weight)
        exchange = _ionizing_es_impact_combine(+, exchange, _ionizing_es_impact_scale(receipt, w))
        secondary, ion = map(Q, outcome.secondary), map(Q, outcome.ion)
        newborn_energy += w * (Q(me) * sum(abs2, secondary) + Q(mi) * sum(abs2, ion)) / 2
        newborn_momentum = map(newborn_momentum, secondary, ion) do total, u, v
            total + w * (Q(me) * u + Q(mi) * v)
        end
        push!(outcomes, outcome)
    end
    exchange == saved.last_impact &&
        cooling.kinetic_loss == saved.last.kinetic_loss &&
        cooling.recoil == saved.last.recoil &&
        (history === nothing || cooling.bath_work == history.last_bath_work) ||
        throw(ArgumentError("impact recoil latest receipts differ from replay"))
    return (;
        outcomes,
        previous,
        reference = (energy = newborn_energy, momentum = newborn_momentum),
    )
end

function _ionizing_es_check_impact_stock(
    st,
    exchange,
    stock,
    primary_mass,
    binding,
    count,
    loss,
    recoil,
    work,
)
    energy = exchange.kinetic_before - stock.energy
    momentum = map(-, exchange.momentum_before, stock.momentum)
    # Subtract the consumed targets to isolate the incident primaries.
    spread = 2 * primary_mass * energy - sum(abs2, momentum)
    spread >= 0 ||
        throw(ArgumentError("impact recoil original stock and primary moments do not balance"))
    # The incoming relative energy is unavailable to the center of mass.
    # After scattering use the actual represented kinetic energy, including
    # lab rounding. Both sums of momenta obey |P|² <= 2 M K exactly.
    mass = primary_mass + stock.mass
    center = exchange.kinetic_before - binding - exchange.available
    sum(abs2, exchange.momentum_before) <= 2 * mass * center ||
        throw(ArgumentError("impact recoil incoming momentum exceeds center-of-mass energy"))
    sum(abs2, exchange.momentum_after) <= 2 * mass * exchange.kinetic_after ||
        throw(ArgumentError("impact recoil outgoing momentum exceeds kinetic energy"))

    # The outgoing primary and the two newborns each have their own
    # kinetic energy budget. A single primary has no velocity dispersion.
    final_energy = energy - loss - work
    final_momentum = map(-, momentum, recoil)
    final_spread = 2 * primary_mass * final_energy - sum(abs2, final_momentum)
    final_spread >= 0 ||
        throw(ArgumentError("impact recoil earlier outgoing primary moments do not balance"))
    born_energy = exchange.kinetic_after - final_energy
    born_momentum = map(-, exchange.momentum_after, final_momentum)
    sum(abs2, born_momentum) <= 2 * stock.mass * born_energy ||
        throw(ArgumentError("impact recoil earlier newborn moments do not balance"))
    count != 1 ||
        (iszero(spread) && iszero(final_spread)) ||
        throw(ArgumentError("a single impact primary cannot have velocity dispersion"))

    # Every pair uses one common weight. Expanding the relative kinetic
    # energy fixes the weighted dot product of the two incident velocities.
    # The frame work fixes that of the cooled primary and the same target.
    # After subtracting the means, both must fit the target variance.
    relative = binding + exchange.available
    target_spread = 2 * stock.mass * stock.energy - sum(abs2, stock.momentum)
    joint = stock.mass * energy + primary_mass * stock.energy - mass * relative
    covariance = joint - sum(map(*, momentum, stock.momentum))
    final_covariance = joint - stock.mass * work - sum(map(*, final_momentum, stock.momentum))
    covariance^2 <= spread * target_spread && final_covariance^2 <= final_spread * target_spread ||
        throw(ArgumentError("earlier impact energy or work disagrees with its target velocities"))
    if st.cross_section isa _IonizingESTabulatedSection
        # The difference of the velocities can be constant even if
        # neither population has a single velocity.
        uniform =
            stock.mass^2 * spread + primary_mass^2 * target_spread ==
            2 * primary_mass * stock.mass * covariance
        _ionizing_es_check_earlier_area(st, primary_mass, count, loss, recoil, relative, uniform)
    end
    _ionizing_es_check_impact_rounding(st.impact_recoil, exchange, primary_mass, mass)
    return born_energy, born_momentum
end

# For each rounded component x, its absolute error is at most
# max(eps(T) * abs(x), nextfloat(zero(T))) / 2. Apply that bound to
# the two Jacobi modes and the assembled lab velocities separately.
function _ionizing_es_check_impact_rounding(
    impact::_IonizingESImpactRecoil{T},
    exchange,
    primary_mass,
    mass,
) where {T}
    Q = _exact_rational
    q = Q(eps(T))
    electron = Q(impact.frame.electron_fraction) * exchange.available
    ion = exchange.available - electron
    lab = exchange.kinetic_after - exchange.lab_rounding
    reduced_ion = 2 * primary_mass * (mass - 2 * primary_mass) / mass
    for (energy, change, m) in (
        (electron, exchange.electron_mode_rounding, primary_mass / 2),
        (ion, exchange.ion_mode_rounding, reduced_ion),
        (lab, exchange.lab_rounding, mass),
    )
        # Defer the subnormal term for ordinary energies.
        excess = abs(change) - 2 * q * energy
        energy > 0 &&
            energy + change > 0 &&
            (excess <= 0 || 2 * q * excess <= 3 * m * Q(nextfloat(zero(T)))^2) ||
            throw(ArgumentError("earlier impact energy change exceeds velocity rounding"))
    end
    # The exact assembly conserves momentum even with rounded Jacobi
    # vectors. Only the final lab rounding contributes to this difference.
    delta = map(-, exchange.momentum_after, exchange.momentum_before)
    excess = 4 * sum(abs2, delta) - 2 * mass * q^2 * lab
    excess <= 0 ||
        excess <= 3 * mass^2 * Q(nextfloat(zero(T)))^2 ||
        throw(ArgumentError("earlier impact momentum change exceeds velocity rounding"))
    return nothing
end
