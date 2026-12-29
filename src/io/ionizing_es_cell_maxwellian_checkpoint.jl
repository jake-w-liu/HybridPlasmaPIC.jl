const _CELL_MAXWELL_IONIZING_ES_CHECKPOINT_KEYS = (
    _IONIZING_ES_CHECKPOINT_KEYS...,
    :neutral_cell_baths,
    :cell_bath_remaining,
    :birth_cell_targets,
    :last_bath_work,
    :bath_work,
    :bath_witnesses,
    :bath_batch_rng_before,
)
const _TRANSPORTED_CELL_MAXWELL_IONIZING_ES_CHECKPOINT_KEYS = (
    _CELL_MAXWELL_IONIZING_ES_CHECKPOINT_KEYS...,
    :cell_bath_transport,
    :cell_bath_transport_opening,
)

struct _IonizingESCellMaxwellReplay{T}
    targets::Vector{_IonizingESCellMaxwellTarget{T}}
    remaining::Vector{_IonizingESCellMaxwellState{T}}
    last_by_cell::Dict{Int,_IonizingESMaxwellDebit}
    last_debit::_IonizingESMaxwellDebit
    total_debit::_IonizingESMaxwellDebit
    last_bath_work::_IonizingESQ
    bath_work::_IonizingESQ
    witnesses::Vector{_IonizingESMaxwellWitness{T}}
    batch_rng_before::Union{Nothing,Random.Xoshiro}
    transport::Union{Nothing,_IonizingESCellMaxwellTransport}
end

function _ionizing_es_cell_maxwell_checkpoint_policy(st, tabulated)
    base = length(st.inner.g.n) == 1 ? 53 : 55
    if st.thermal_bath.transport !== nothing
        return (
            base + Int(tabulated) + 4,
            :ballistic_moment_cell_maxwellian_transport_before_reaction_v2,
            _TRANSPORTED_CELL_MAXWELL_IONIZING_ES_CHECKPOINT_KEYS,
        )
    end
    return (
        base + Int(tabulated),
        :cell_maxwellian_bath_post_drift_backprime_v1,
        _CELL_MAXWELL_IONIZING_ES_CHECKPOINT_KEYS,
    )
end

# Empty transported cells share a zero debit. Serialization copies each
# BigInt separately, so give every stored moment independent integers.
function _ionizing_es_checkpoint_moments(row)
    return (
        mass = deepcopy(row.mass),
        energy = deepcopy(row.energy),
        momentum = map(deepcopy, row.momentum),
    )
end

function _ionizing_es_cell_maxwell_checkpoint_fields(bath::_IonizingESCellMaxwellBath)
    result = (
        neutral_cell_baths = deepcopy(bath.rows),
        cell_bath_remaining = map(
            row -> _ionizing_es_checkpoint_moments(row.moments),
            bath.remaining,
        ),
        birth_cell_targets = copy(bath.targets),
        last_bath_work = deepcopy(bath.last_bath_work),
        bath_work = deepcopy(bath.bath_work),
        bath_witnesses = copy(bath.witnesses),
        bath_batch_rng_before = deepcopy(bath.batch_rng_before),
    )
    bath.transport === nothing && return result
    return (;
        result...,
        cell_bath_transport = :ballistic_moments,
        cell_bath_transport_opening = map(_ionizing_es_checkpoint_moments, bath.transport.before),
    )
end

function _ionizing_es_replay_cell_maxwell_transport(
    s,
    st::IonizingElectrostaticPIC{D,T},
    bath::_IonizingESCellMaxwellBath{T},
    older,
    recent,
) where {D,T}
    before = s.cell_bath_transport_opening
    s.cell_bath_transport === :ballistic_moments &&
        before isa Vector{_IonizingESMaxwellDebit} &&
        length(before) == length(bath.rows) &&
        all(row -> all(q -> denominator(q) > 0, (row.mass, row.energy, row.momentum...)), before) ||
        throw(ArgumentError("invalid opening cell Maxwellian transport inventory or policy"))
    initial_total = _ionizing_es_cell_maxwell_total(bath.initial)
    _ionizing_es_cell_maxwell_total(before) ==
    _ionizing_es_maxwell_combine(-, initial_total, older.total) &&
        (s.step > 1 || isequal(before, bath.initial)) || throw(
        ArgumentError("cell Maxwellian transport opening differs from the accepted inventory"),
    )
    # Cold cells with no flow along the grid stay in their original
    # cells regardless of the missing durations. The first projection
    # rounds each group once. Its heaviest cell keeps the remainder and
    # all others are then exactly representable until a reaction occurs.
    stationary(row) = iszero(row.thermal_energy) && all(d -> iszero(row.velocity[d]), 1:D)
    if s.step > 1 && (s.step == 2 || isempty(older.by_cell)) && all(stationary, bath.rows)
        expected = _ionizing_es_bound_cell_maxwell(bath.initial)
        for (j, debit) in older.by_cell
            expected[j] = _ionizing_es_maxwell_combine(-, expected[j], debit)
        end
        before == expected ||
            throw(ArgumentError("stationary cell Maxwellian inventory differs before transport"))
    end
    # Identical packets translate to identical moments before projection,
    # regardless of the missing first interval. This remains true at later
    # times if projection was exact and there have been no withdrawals.
    if s.step > 1 && all(==(first(bath.initial)), bath.initial)
        projected = _ionizing_es_bound_cell_maxwell(bath.initial)
        if s.step == 2 || (isempty(older.by_cell) && projected == bath.initial)
            for (j, debit) in older.by_cell
                projected[j] = _ionizing_es_maxwell_combine(-, projected[j], debit)
            end
            before == projected ||
                throw(ArgumentError("periodic transport cannot concentrate a uniform cell bath"))
        end
    end
    if s.step > 1
        # A cold common drift remains cold after mixing. Different drifts
        # or warm packets can physically concentrate in a receiving cell.
        occupied = findfirst(row -> !iszero(row.inventory), bath.rows)
        if occupied !== nothing
            velocity = bath.rows[occupied].velocity
            coherent(row) =
                iszero(row.inventory) || (iszero(row.thermal_energy) && row.velocity == velocity)
            if all(coherent, bath.rows)
                # The first addition is exact. Every later rounding error
                # is at most the final clock's predecessor gap.
                time = _exact_rational(s.time)
                elapsed = time - _exact_rational(s.inner.last_dt)
                uncertainty = (s.step - 1) * (time - _exact_rational(prevfloat(s.time)))
                motion =
                    _ionizing_es_cold_motion(st.inner.g, velocity, elapsed, uncertainty, s.step - 1)
                # Withdrawing cold targets leaves exactly the same velocity.
                # Even across lines the common carrier only moves roundoff.
                withdrawals = if isempty(older.by_cell)
                    nothing
                else
                    shape = st.inner.g.n
                    regions = _ionizing_es_transport_region(velocity, shape)
                    taken = fill(zero(_IonizingESQ), regions)
                    for (j, debit) in older.by_cell
                        index = Tuple(CartesianIndices(shape)[j])
                        region = _ionizing_es_transport_region(velocity, index)
                        taken[region...] += debit.mass
                    end
                    taken
                end
                _ionizing_es_check_cold_mixing(
                    st.inner.g.n,
                    velocity,
                    s.step - 1,
                    map(row -> row.mass, bath.initial),
                    map(row -> row.mass, before);
                    moments = true,
                    withdrawals,
                    motion...,
                )
            end
        end
    end
    opening = [_ionizing_es_cell_maxwell_state(T, row) for row in before]
    translated = _ionizing_es_translate_cell_maxwell(st.inner.g, opening, s.inner.last_dt)
    z = _ionizing_es_maxwell_zero_debit()
    total_debit = [
        _ionizing_es_maxwell_combine(+, get(older.by_cell, j, z), get(recent.by_cell, j, z)) for
        j in eachindex(before)
    ]
    transport = _IonizingESCellMaxwellTransport(deepcopy(before), total_debit)
    return translated, transport
end

function _ionizing_es_replay_cell_maxwell_bath(
    s,
    st::IonizingElectrostaticPIC{D,T},
    bath::_IonizingESCellMaxwellBath{T},
    e,
    last_e,
) where {D,T}
    targets = s.birth_cell_targets
    targets isa Vector{_IonizingESCellMaxwellTarget{T}} && length(targets) == s.total.events ||
        throw(
            ArgumentError(
                "cell Maxwellian ionization target provenance differs from its birth count",
            ),
        )
    _ionizing_es_validate_sampled_bath_receipts(s, T)
    ncell = length(bath.rows)
    old_events = s.total.events - s.last.events
    start = s.initial_counts[1]
    older = _ionizing_es_cell_maxwell_debits(
        bath.unit_mass,
        ncell,
        view(targets, 1:old_events),
        view(e.weight, start+1:start+old_events),
    )
    last_targets = view(targets, old_events+1:s.total.events)
    recent = _ionizing_es_cell_maxwell_debits(
        bath.unit_mass,
        ncell,
        last_targets,
        view(e.weight, last_e),
    )
    total = _ionizing_es_maxwell_combine(+, older.total, recent.total)
    recent.total.mass == bath.unit_mass * s.last.neutral &&
        total.mass == bath.unit_mass * s.total.neutral || throw(
        ArgumentError("cell Maxwellian ionization debits differ from the saved neutral weights"),
    )
    z = _ionizing_es_maxwell_zero_debit()
    opening, transport = if bath.transport === nothing
        states = [
            _ionizing_es_cell_maxwell_withdraw(T, moments, get(older.by_cell, j, z)) for
            (j, moments) in enumerate(bath.initial)
        ]
        states, nothing
    else
        _ionizing_es_replay_cell_maxwell_transport(s, st, bath, older, recent)
    end
    remaining = copy(opening)
    for (j, debit) in recent.by_cell
        remaining[j] = _ionizing_es_cell_maxwell_withdraw(T, opening[j].moments, debit)
    end
    s.cell_bath_remaining isa Vector{_IonizingESMaxwellDebit} &&
        length(s.cell_bath_remaining) == ncell &&
        all(j -> isequal(s.cell_bath_remaining[j], remaining[j].moments), eachindex(remaining)) ||
        throw(ArgumentError("cell Maxwellian closing moments differ from the saved withdrawals"))
    populated = s.total.neutral - s.last.neutral < st.initial_neutral
    if _ionizing_es_cell_active(st, s.step, first(last_e) - 1, populated)
        batch = _ionizing_es_cell_maxwell_batch(st, bath, opening, e.x)
        _ionizing_es_replay_sampled_batch!(s, st, e, last_e, batch)
        matches = all(zip(batch.cells, batch.samples, last_targets)) do (cell, velocity, saved)
            cell == saved.cell && isequal(velocity, saved.velocity)
        end
        length(batch.cells) == length(batch.samples) == length(last_targets) && matches ||
            throw(ArgumentError("cell Maxwellian ionization donors differ from the batch replay"))
    else
        isempty(last_targets) && isempty(s.bath_witnesses) && s.bath_batch_rng_before === nothing ||
            throw(
                ArgumentError(
                    "inactive cell Maxwellian ionization batch contains reaction operands",
                ),
            )
    end
    return _IonizingESCellMaxwellReplay{T}(
        copy(targets),
        remaining,
        recent.by_cell,
        recent.total,
        total,
        deepcopy(s.last_bath_work),
        deepcopy(s.bath_work),
        copy(s.bath_witnesses),
        deepcopy(s.bath_batch_rng_before),
        transport,
    )
end

function _ionizing_es_restore_cell_maxwell!(
    bath::_IonizingESCellMaxwellBath{T},
    phase::_IonizingESCellMaxwellReplay{T},
) where {T}
    bath.targets = phase.targets
    bath.remaining = phase.remaining
    bath.last_debit = phase.last_by_cell
    bath.last_bath_work = phase.last_bath_work
    bath.bath_work = phase.bath_work
    bath.witnesses = phase.witnesses
    bath.batch_rng_before = phase.batch_rng_before
    if bath.transport !== nothing && phase.transport !== nothing
        bath.transport.before = phase.transport.before
        bath.transport.total_debit = phase.transport.total_debit
    end
    return nothing
end
