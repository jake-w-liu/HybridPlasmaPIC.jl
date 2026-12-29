const _IONIZING_ES_MAXWELL_FIELDS = (
    :neutral_thermal_energy,
    :birth_target_velocities,
    :last_bath_work,
    :bath_work,
    :bath_witnesses,
    :bath_batch_rng_before,
)
const _MAXWELL_IONIZING_ES_CHECKPOINT_KEYS =
    (_MOVING_IONIZING_ES_CHECKPOINT_KEYS..., _IONIZING_ES_MAXWELL_FIELDS...)
const _FED_MAXWELL_IONIZING_ES_CHECKPOINT_KEYS =
    (_MAXWELL_IONIZING_ES_CHECKPOINT_KEYS..., :neutral_feed, :bath_previous_time, :bath_last_feed)

function _ionizing_es_maxwell_checkpoint_policy(bath, tabulated)
    feed = bath.feed
    version, phase, fields = if feed isa _IonizingESProfiledFeed
        (
            tabulated ? 24 : 23,
            tabulated ? :tabulated_profiled_maxwellian_feed_post_drift_backprime :
            :profiled_maxwellian_feed_post_drift_backprime,
            _FED_MAXWELL_IONIZING_ES_CHECKPOINT_KEYS,
        )
    elseif feed !== nothing
        (
            tabulated ? 22 : 21,
            tabulated ? :tabulated_fed_maxwellian_bath_post_drift_backprime :
            :fed_maxwellian_bath_post_drift_backprime,
            _FED_MAXWELL_IONIZING_ES_CHECKPOINT_KEYS,
        )
    else
        (
            tabulated ? 20 : 19,
            tabulated ? :tabulated_maxwellian_bath_post_drift_backprime :
            :maxwellian_bath_post_drift_backprime,
            _MAXWELL_IONIZING_ES_CHECKPOINT_KEYS,
        )
    end
    bath.exhaust === nothing && return version, phase, fields
    clocked = feed === nothing ? (fields..., :bath_previous_time) : fields
    return (
        version + 16,
        :maxwellian_bath_post_reaction_residence_exhaust_v2,
        (clocked..., :neutral_exhaust, :bath_last_exhaust, :bath_total_exhaust),
    )
end

# Detached restore phase verified from a Maxwellian source payload.
struct _IonizingESMaxwellReplay{T}
    targets::Vector{NTuple{3,T}}
    last_debit::_IonizingESMaxwellDebit
    total_debit::_IonizingESMaxwellDebit
    last_bath_work::_IonizingESQ
    bath_work::_IonizingESQ
    witnesses::Vector{_IonizingESMaxwellWitness{T}}
    batch_rng_before::Union{Nothing,Random.Xoshiro}
    previous_time::T
    last_exhaust::Union{Nothing,_IonizingESMaxwellDebit}
    total_exhaust::Union{Nothing,_IonizingESMaxwellDebit}
end

function _ionizing_es_maxwell_checkpoint_fields(st, bath::_IonizingESMaxwellBath)
    fields = (
        neutral_thermal_energy = deepcopy(bath.thermal_energy),
        birth_target_velocities = copy(bath.targets),
        last_bath_work = deepcopy(bath.last_bath_work),
        bath_work = deepcopy(bath.bath_work),
        bath_witnesses = copy(bath.witnesses),
        bath_batch_rng_before = deepcopy(bath.batch_rng_before),
    )
    if bath.feed !== nothing
        fields = (;
            fields...,
            neutral_feed = deepcopy(_ionizing_es_maxwell_feed_record(bath.feed)),
            bath_previous_time = bath.previous_time,
            bath_last_feed = _ionizing_es_maxwell_inflow(
                st,
                bath.feed,
                bath.previous_time,
                st.time,
            ),
        )
    end
    bath.exhaust === nothing && return fields
    if bath.feed === nothing
        fields = (; fields..., bath_previous_time = bath.previous_time)
    end
    return (;
        fields...,
        neutral_exhaust = deepcopy(_ionizing_es_maxwell_exhaust_record(bath.exhaust)),
        bath_last_exhaust = deepcopy(bath.last_exhaust),
        bath_total_exhaust = deepcopy(bath.total_exhaust),
    )
end

# Replay the latest active batch from its detached opening Xoshiro state:
# target draws and Bernoulli draws in primary slot order, the sampled
# targets, the cooled primaries and the latest cooling, recoil and bath work.
function _ionizing_es_replay_maxwell_batch(
    s,
    st::IonizingElectrostaticPIC{D,T},
    bath::_IonizingESMaxwellBath{T},
    e,
    last_e,
    older_debit,
    last_targets,
    older_exhaust,
) where {D,T}
    witnesses = s.bath_witnesses
    before = s.bath_batch_rng_before
    opening_rows = first(last_e) - 1
    remaining =
        _ionizing_es_neutral_supply(st, s.time, older_exhaust) - (s.total.neutral - s.last.neutral)
    active =
        s.step > 0 &&
        opening_rows > 0 &&
        remaining > 0 &&
        _ionizing_es_has_cross_section(st.cross_section)
    if !active
        before === nothing && isempty(witnesses) || throw(
            ArgumentError("inactive Maxwellian ionization batch contains source RNG operands"),
        )
        return nothing
    end
    batch = _ionizing_es_maxwell_batch(
        st,
        bath,
        st.cross_section,
        remaining,
        older_debit,
        s.time,
        older_exhaust,
    )
    _ionizing_es_replay_sampled_batch!(s, st, e, last_e, batch)
    isequal(batch.samples, last_targets) ||
        throw(ArgumentError("Maxwellian ionization sampled targets differ from the batch replay"))
    return nothing
end

function _ionizing_es_replay_sampled_batch!(
    s,
    st::IonizingElectrostaticPIC{D,T},
    e,
    last_e,
    batch,
) where {D,T}
    before = s.bath_batch_rng_before
    witnesses = s.bath_witnesses
    before isa Random.Xoshiro &&
        before !== s.rng &&
        before !== st.rng &&
        before !== st.candidate_rng ||
        throw(ArgumentError("Maxwellian ionization bath requires a detached batch RNG operand"))
    _validate_collisional_rng(before)
    replay = deepcopy(before)
    corrected = s.source_policy === _IONIZING_ES_RESOLVED_THERMAL_DRIFT
    corrected || (batch.corrected[] = nothing)
    opening_rows = first(last_e) - 1
    me, dt = st.factors[1][2], s.inner.last_dt
    sizehint!(batch.primaries, length(witnesses))
    # Births append in primary slot order and only selected primaries change.
    # Recover their incoming velocities from the ordered witnesses.
    for p = 1:opening_rows
        next = length(batch.primaries) + 1
        witness = next <= length(witnesses) ? witnesses[next] : nothing
        selected = witness !== nothing && witness.primary_id == e.id[p]
        velocity = selected ? witness.incoming : ntuple(c -> e.v[c][p], 3)
        all(isfinite, velocity) ||
            throw(ArgumentError("Maxwellian ionization replay requires finite primaries"))
        result = _ionization_select_target!(batch, velocity, me, st.E_iz, zero(T), dt, replay, p)
        result == selected ||
            throw(ArgumentError("Maxwellian ionization selected primaries differ from RNG replay"))
    end
    length(batch.primaries) == length(witnesses) ||
        throw(ArgumentError("Maxwellian ionization selected primary count differs from replay"))
    corrected &&
        batch.corrected[] !== true &&
        throw(ArgumentError("Maxwellian target drift policy differs from the batch replay"))
    all(k -> isequal(getfield(replay, k), getfield(s.rng, k)), fieldnames(typeof(replay))) ||
        throw(ArgumentError("Maxwellian ionization final RNG differs from the batch replay"))
    z = zero(_IonizingESQ)
    cooling = _IonizingESCooling(z, (z, z, z), z)
    for (k, (row, witness, birth)) in enumerate(zip(batch.primaries, witnesses, last_e))
        weight = e.weight[birth]
        isequal(weight, e.weight[row]) && all(d -> isequal(e.x[d][row], e.x[d][birth]), 1:D) ||
            throw(
                ArgumentError(
                    "Maxwellian ionization primary and birth pair differ in weight or position",
                ),
            )
        frame = batch.frames[k]
        cooled = _ionization_primary_after(frame, witness.incoming, me, st.E_iz, zero(T))
        isequal(cooled, ntuple(c -> e.v[c][row], 3)) ||
            throw(ArgumentError("Maxwellian ionization primary velocity differs from replay"))
        _record_ionization_cooling!(cooling, witness.incoming, cooled, me, weight, frame)
    end
    cooling.kinetic_loss == s.last.kinetic_loss &&
        cooling.recoil == s.last.recoil &&
        cooling.bath_work == s.last_bath_work ||
        throw(ArgumentError("Maxwellian ionization latest receipts differ from replay"))
    return nothing
end

function _ionizing_es_validate_sampled_bath_receipts(s, ::Type{T}) where {T}
    s.last_bath_work isa _IonizingESQ &&
        s.bath_work isa _IonizingESQ &&
        denominator(s.last_bath_work) > 0 &&
        denominator(s.bath_work) > 0 &&
        (!iszero(s.last.events) || iszero(s.last_bath_work)) &&
        (!iszero(s.total.events) || iszero(s.bath_work)) &&
        (s.last.events != s.total.events || s.last_bath_work == s.bath_work) ||
        throw(ArgumentError("invalid Maxwellian ionization target-frame work receipt"))
    s.bath_witnesses isa Vector{_IonizingESMaxwellWitness{T}} &&
        length(s.bath_witnesses) == s.last.events &&
        s.bath_batch_rng_before isa Union{Nothing,Random.Xoshiro} ||
        throw(ArgumentError("latest Maxwellian ionization witnesses differ from the birth count"))
    return nothing
end

# Earlier exhaust removes the same fraction of mass and energy before
# rounding. Subtract the kinetic energy per mass of common velocity
# components first so a fast uniform drift cannot hide a loss of heat.
function _ionizing_es_exhaust_energy(st, bath, debit, removed, supplied, exposure, common)
    iszero(removed.mass) && return nothing
    Q = _exact_rational
    unit = _ionizing_es_maxwell_unit_mass(st)
    initial = unit * st.initial_neutral
    added = supplied - initial
    specific(v) = sum(abs2, map(Q, v)) / 2 - common
    seed = if !iszero(initial)
        specific(st.neutral_velocity) + bath.thermal_energy / initial
    end
    inlet = if bath.feed !== nothing && !iszero(added)
        specific(bath.feed.velocity) + bath.feed.thermal_energy_per_neutral / unit
    end
    a, b = something(seed, inlet), something(inlet, seed)
    available = a * initial + b * added
    reaction = debit.energy - common * debit.mass
    taken = removed.energy - common * removed.mass

    # Unroll the linear retained fractions. Each earlier addition or
    # withdrawal contributes at most the whole-run removal fraction d.
    # The rounded transfer errors have the same total coefficient since
    # sum(f_j * prod(1-f_k for k>j)) = 1 - prod(1-f_j).
    d = min(one(exposure), 2 * exposure / (2 + exposure))
    error = d / (big(1) << (_IONIZING_ES_STOCK_BITS - 1))
    # The energy in the rounding frame is at most the lab energy K,
    # and the frame's own bulk kinetic energy at most 4K. Cauchy bounds
    # the slip term by 4K. See docs/IONIZING_ELECTROSTATIC.md.
    margin = 9 * error * available
    lower = max(
        min(a, b) * removed.mass - d * reaction,
        (a * initial - reaction) * exposure / (1 + exposure),
    )
    upper = min(max(a, b) * (removed.mass + d * debit.mass + error * supplied), d * available)
    lower - margin <= taken <= upper + margin ||
        throw(ArgumentError("earlier Maxwellian exhaust energy differs from its mass and supply"))
    return nothing
end

# Reactions use the opening stock, so a spurious earlier drain can change
# the next draw even when the latest interval has zero exposure.
function _ionizing_es_check_earlier_exhaust(st, bath, step, time, debit, removed, targets)
    step <= 1 && return nothing # The initial history is already checked.
    start = zero(time)
    if step == 2
        # The first step ended at the stored opening time. Its entire
        # reaction debit is known, including any feed up to that time.
        stock = _ionizing_es_maxwell_state(st, bath, debit, time, nothing)
        expected = _ionizing_es_maxwell_split(bath.exhaust, start, time, stock)
        removed == expected.removed ||
            throw(ArgumentError("first Maxwellian exhaust differs from replay"))
        return nothing
    end

    # Earlier intervals are absent. With exposure x, a step removes at
    # most x times the supplied mass. It removes at least the fraction
    # r*x/(1+x) of its pre-drain mass, where r bounds rounding down.
    # If M is the initial mass minus all earlier reactions and R the
    # total drain, that pre-drain mass is at least M-R plus this drain.
    # Thus each drain is at least r*x*(M-R)/(1+(1-r)*X) for total
    # exposure X. Summing gives (1+X)*R >= r*X*M, also when M <= 0.
    exposure = _ionizing_es_maxwell_exposure(bath.exhaust, start, time)
    unit = _ionizing_es_maxwell_unit_mass(st)
    supplied = unit * _ionizing_es_neutral_supply(st, time, nothing)
    initial = unit * st.initial_neutral - debit.mass
    scale = big(1) << (_IONIZING_ES_STOCK_BITS - 1)
    _ionizing_es_exhaust_bound(removed.mass, supplied, exposure) &&
        scale * (1 + exposure) * removed.mass >= (scale - 1) * exposure * initial ||
        throw(ArgumentError("earlier Maxwellian exhaust disagrees with the integrated exposure"))
    # A shared velocity component makes the slip exactly zero at each
    # drain. Its momentum must leave with the same rounded mass.
    feed = bath.feed
    drift = iszero(st.initial_neutral) && feed !== nothing ? feed.velocity : st.neutral_velocity
    common = zero(_IonizingESQ)
    unfed = supplied == unit * st.initial_neutral
    for d = 1:3
        u = drift[d]
        feed === nothing || unfed || feed.velocity[d] == u || continue
        all(v -> v[d] == u, targets) || continue
        removed.momentum[d] == removed.mass * _exact_rational(u) ||
            throw(ArgumentError("earlier Maxwellian exhaust changed a common velocity"))
        common += _exact_rational(u)^2 / 2
    end
    return _ionizing_es_exhaust_energy(st, bath, debit, removed, supplied, exposure, common)
end

function _ionizing_es_replay_maxwell_bath(
    s,
    st::IonizingElectrostaticPIC{D,T},
    bath::_IonizingESMaxwellBath{T},
    e,
    last_e,
) where {D,T}
    s.neutral_thermal_energy isa _IonizingESQ &&
        denominator(s.neutral_thermal_energy) > 0 &&
        s.neutral_thermal_energy == bath.thermal_energy ||
        throw(ArgumentError("ionizing ES checkpoint Maxwellian bath configuration differs"))
    previous_time = if bath.feed === nothing && bath.exhaust === nothing
        zero(T)
    else
        s.bath_previous_time isa T ||
            throw(ArgumentError("ionizing ES checkpoint bath clock precision differs"))
        _ionizing_es_maxwell_validate_bath_clock(
            s.bath_previous_time,
            s.time,
            s.step,
            s.inner.last_dt,
        )
        s.bath_previous_time
    end
    if bath.feed !== nothing
        feed = _ionizing_es_maxwell_feed_record(bath.feed)
        typeof(s.neutral_feed) === typeof(feed) && isequal(s.neutral_feed, feed) ||
            throw(ArgumentError("ionizing ES checkpoint neutral feed configuration differs"))
        expected_feed = _ionizing_es_maxwell_inflow(st, bath.feed, previous_time, s.time)
        typeof(s.bath_last_feed) === typeof(expected_feed) &&
            isequal(s.bath_last_feed, expected_feed) ||
            throw(ArgumentError("ionizing ES checkpoint neutral feed receipt differs"))
    end
    last_exhaust, total_exhaust, older_exhaust = if bath.exhaust === nothing
        nothing, nothing, nothing
    else
        config = _ionizing_es_maxwell_exhaust_record(bath.exhaust)
        typeof(s.neutral_exhaust) === typeof(config) && isequal(s.neutral_exhaust, config) ||
            throw(ArgumentError("ionizing ES checkpoint neutral exhaust configuration differs"))
        prior = _ionizing_es_maxwell_validate_exhaust(
            s.bath_last_exhaust,
            s.bath_total_exhaust,
            s.step,
        )
        s.bath_last_exhaust, s.bath_total_exhaust, prior
    end
    targets = s.birth_target_velocities
    targets isa Vector{NTuple{3,T}} &&
        length(targets) == s.total.events &&
        all(u -> all(isfinite, u), targets) ||
        throw(ArgumentError("invalid Maxwellian ionization target provenance"))
    _ionizing_es_validate_sampled_bath_receipts(s, T)
    witnesses = s.bath_witnesses
    # Without recombination every birth row remains after the initial rows.
    start = s.initial_counts[1]
    old_events = s.total.events - s.last.events
    unit_mass = _ionizing_es_maxwell_unit_mass(st)
    older = _ionizing_es_maxwell_debit(
        unit_mass,
        view(targets, 1:old_events),
        view(e.weight, start+1:start+old_events),
    )
    last_targets = view(targets, old_events+1:s.total.events)
    recent = _ionizing_es_maxwell_debit(
        unit_mass,
        last_targets,
        view(e.weight, start+old_events+1:start+s.total.events),
    )
    total = _ionizing_es_maxwell_combine(+, older, recent)
    previous_state = _ionizing_es_maxwell_state(st, bath, older, previous_time, older_exhaust)
    if bath.exhaust !== nothing
        _ionizing_es_check_earlier_exhaust(
            st,
            bath,
            s.step,
            previous_time,
            older,
            older_exhaust,
            view(targets, 1:old_events),
        )
        stock = _ionizing_es_maxwell_state(st, bath, total, s.time, older_exhaust)
        expected = _ionizing_es_maxwell_split(bath.exhaust, previous_time, s.time, stock)
        expected.removed == last_exhaust || throw(
            ArgumentError("ionizing ES checkpoint latest neutral exhaust differs from replay"),
        )
    end
    state = _ionizing_es_maxwell_state(st, bath, total, s.time, total_exhaust)
    iszero(previous_state.mass) || _ionizing_es_maxwell_parameters(T, previous_state)
    iszero(state.mass) || _ionizing_es_maxwell_parameters(T, state)
    _ionizing_es_replay_maxwell_batch(s, st, bath, e, last_e, older, last_targets, older_exhaust)
    return _IonizingESMaxwellReplay{T}(
        copy(targets),
        recent,
        total,
        deepcopy(s.last_bath_work),
        deepcopy(s.bath_work),
        copy(witnesses),
        deepcopy(s.bath_batch_rng_before),
        previous_time,
        deepcopy(last_exhaust),
        deepcopy(total_exhaust),
    )
end
