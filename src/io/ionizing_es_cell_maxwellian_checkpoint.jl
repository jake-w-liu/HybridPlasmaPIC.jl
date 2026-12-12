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
end

function _ionizing_es_cell_maxwell_checkpoint_policy(st, tabulated)
    base = length(st.inner.g.n) == 1 ? 53 : 55
    return (
        base + Int(tabulated),
        :cell_maxwellian_bath_post_drift_backprime_v1,
        _CELL_MAXWELL_IONIZING_ES_CHECKPOINT_KEYS,
    )
end

function _ionizing_es_cell_maxwell_checkpoint_fields(bath::_IonizingESCellMaxwellBath)
    return (
        neutral_cell_baths = deepcopy(bath.rows),
        cell_bath_remaining = deepcopy(map(row -> row.moments, bath.remaining)),
        birth_cell_targets = copy(bath.targets),
        last_bath_work = deepcopy(bath.last_bath_work),
        bath_work = deepcopy(bath.bath_work),
        bath_witnesses = copy(bath.witnesses),
        bath_batch_rng_before = deepcopy(bath.batch_rng_before),
    )
end

function _ionizing_es_replay_cell_maxwell_bath(
    s, st::IonizingElectrostaticPIC{D,T}, bath::_IonizingESCellMaxwellBath{T}, e, last_e,
) where {D,T}
    targets = s.birth_cell_targets
    targets isa Vector{_IonizingESCellMaxwellTarget{T}} && length(targets) == s.total.events ||
        throw(ArgumentError("cell Maxwellian ionization target provenance differs from its birth count"))
    _ionizing_es_validate_sampled_bath_receipts(s, T)
    ncell = length(bath.rows)
    old_events = s.total.events - s.last.events
    start = s.initial_counts[1]
    older = _ionizing_es_cell_maxwell_debits(
        bath.unit_mass, ncell, view(targets, 1:old_events), view(e.weight, start+1:start+old_events),
    )
    last_targets = view(targets, old_events+1:s.total.events)
    recent = _ionizing_es_cell_maxwell_debits(
        bath.unit_mass, ncell, last_targets, view(e.weight, last_e),
    )
    total = _ionizing_es_maxwell_combine(+, older.total, recent.total)
    recent.total.mass == bath.unit_mass * s.last.neutral &&
        total.mass == bath.unit_mass * s.total.neutral ||
        throw(ArgumentError("cell Maxwellian ionization debits differ from the saved neutral weights"))
    z = _ionizing_es_maxwell_zero_debit()
    opening = [
        _ionizing_es_cell_maxwell_withdraw(T, moments, get(older.by_cell, j, z)) for
        (j, moments) in enumerate(bath.initial)
    ]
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
            throw(ArgumentError("inactive cell Maxwellian ionization batch contains reaction operands"))
    end
    return _IonizingESCellMaxwellReplay{T}(
        copy(targets), remaining, recent.by_cell, recent.total, total,
        deepcopy(s.last_bath_work), deepcopy(s.bath_work), copy(s.bath_witnesses),
        deepcopy(s.bath_batch_rng_before),
    )
end

function _ionizing_es_restore_cell_maxwell!(bath::_IonizingESCellMaxwellBath{T}, phase::_IonizingESCellMaxwellReplay{T}) where {T}
    bath.targets = phase.targets
    bath.remaining = phase.remaining
    bath.last_debit = phase.last_by_cell
    bath.last_bath_work = phase.last_bath_work
    bath.bath_work = phase.bath_work
    bath.witnesses = phase.witnesses
    bath.batch_rng_before = phase.batch_rng_before
    return nothing
end
