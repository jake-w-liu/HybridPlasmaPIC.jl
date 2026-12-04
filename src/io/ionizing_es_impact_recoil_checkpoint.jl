const _IMPACT_IONIZING_ES_CHECKPOINT_KEYS = (
    _MOVING_IONIZING_ES_CHECKPOINT_KEYS...,
    :impact_configuration,
    :impact_witnesses,
    :impact_direction_rng_before,
    :last_impact,
    :total_impact,
)

function _ionizing_es_replay_impact_directions(saved, witnesses, ::Type{T}) where {T}
    before = saved.impact_direction_rng_before
    if isempty(witnesses)
        before === nothing ||
            throw(ArgumentError("empty impact recoil batch contains direction RNG operands"))
        return nothing
    end
    before isa Random.Xoshiro && before !== saved.rng ||
        throw(ArgumentError("impact recoil requires a detached direction RNG operand"))
    _validate_collisional_rng(before)
    replay = deepcopy(before)
    for witness in witnesses
        isequal(
            _ionizing_es_impact_directions(replay, T),
            (witness.electron_direction, witness.ion_direction),
        ) || throw(ArgumentError("impact recoil Jacobi directions differ from RNG replay"))
    end
    all(k -> isequal(getfield(replay, k), getfield(saved.rng, k)), fieldnames(typeof(replay))) ||
        throw(ArgumentError("impact recoil final RNG differs from the direction stream replay"))
    return nothing
end

function _ionizing_es_replay_impact(
    saved,
    st::IonizingElectrostaticPIC{D,T},
    impact::_IonizingESImpactRecoil{T},
    e,
    i,
    last_e,
    last_i,
) where {D,T}
    expected = _ionizing_es_impact_config(impact)
    typeof(saved.impact_configuration) === typeof(expected) &&
        isequal(saved.impact_configuration, expected) ||
        throw(ArgumentError("ionizing ES checkpoint finite-mass impact configuration differs"))
    witnesses = saved.impact_witnesses
    witnesses isa Vector{_IonizingESImpactWitness{T}} &&
        length(witnesses) == saved.last.events ||
        throw(ArgumentError("latest impact recoil witnesses differ from the accepted birth count"))
    _ionizing_es_replay_impact_directions(saved, witnesses, T)
    _ionizing_es_check_impact(saved.last_impact, saved.last.binding, saved.last.events)
    _ionizing_es_check_impact(saved.total_impact, saved.total.binding, saved.total.events)
    iszero(saved.total.events) || _ionizing_es_has_cross_section(st.cross_section) ||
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
    cooling = _IonizingESCooling(zero_value, (zero_value, zero_value, zero_value), nothing)
    newborn_energy = zero_value
    newborn_momentum = (zero_value, zero_value, zero_value)
    me, mi = st.factors[1][2], st.factors[2][2]
    Q = _exact_rational
    remaining_before = st.initial_neutral - (saved.total.neutral - saved.last.neutral)
    rate, batch = isempty(witnesses) ? (zero(T), nothing) :
                  _ionizing_es_target_rates(st, st.cross_section, remaining_before)
    event_frame = batch === nothing ? impact.frame : batch
    exchange = _ionizing_es_zero_impact()
    opening_rows = first(last_e) - 1
    # Stable accepted primary order is the canonical ascending particle index.
    # Avoid indexing every prior marker when this completed boundary had no events.
    indices = isempty(witnesses) ? Dict{UInt64,Int}() :
              Dict(e.id[p] => p for p = 1:opening_rows)
    previous_row = 0
    outcomes = _IonizingESImpactOutcome{T}[]
    sizehint!(outcomes, length(witnesses))
    for (witness, pe, pi) in zip(witnesses, last_e, last_i)
        row = get(indices, witness.primary_id, 0)
        previous_row < row <= opening_rows ||
            throw(ArgumentError("impact recoil primary identity or event order differs"))
        previous_row = row
        weight = e.weight[pe]
        isequal(weight, e.weight[row]) &&
            isequal(weight, i.weight[pi]) &&
            all(d -> isequal(e.x[d][row], e.x[d][pe]), 1:D) ||
            throw(ArgumentError("impact recoil primary and birth pair do not share weight and position"))
        all(isfinite, witness.incoming) ||
            throw(ArgumentError("impact recoil requires finite incoming velocities"))
        probability = _ionization_candidate_probability(
            event_frame, witness.incoming, me, st.E_iz, rate, saved.inner.last_dt,
        )
        probability !== nothing && probability > zero(T) ||
            throw(ArgumentError("impact recoil birth has no represented collision probability"))
        outcome, receipt = _ionizing_es_impact_outcome(impact.frame, witness, me, mi, st.E_iz)
        isequal(outcome.primary, ntuple(c -> e.v[c][row], 3)) ||
            throw(ArgumentError("impact recoil primary velocity differs from original operands"))
        _record_ionization_cooling!(cooling, witness.incoming, outcome.primary, me, weight, impact.frame.drift)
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
        cooling.recoil == saved.last.recoil ||
        throw(ArgumentError("impact recoil latest receipts differ from replay"))
    return (
        outcomes = outcomes,
        reference = (energy = newborn_energy, momentum = newborn_momentum),
    )
end
