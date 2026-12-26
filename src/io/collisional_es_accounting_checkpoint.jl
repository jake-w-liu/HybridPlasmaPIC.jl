function _ces_validate_accounted_clock(runs, time::T, count, last_dt) where {T}
    replayed = previous = zero(T)
    accepted = 0
    for run in runs
        isfinite(run.dt) && !isequal(run.dt, previous) && 0 < run.count <= count - accepted ||
            throw(ArgumentError("collisional ES accounted duration run is invalid"))
        _require_resolved_dt("collisional ES accounted duration", run.dt)
        run.dt > zero(T) ||
            throw(ArgumentError("collisional ES accounted duration must be positive"))
        replayed = _fixed_step_replayed_time(run.dt, run.count, replayed)
        accepted += run.count
        previous = run.dt
    end
    accepted == count && isequal(replayed, time) && isequal(previous, last_dt) ||
        throw(ArgumentError("collisional ES clock differs from its accounted intervals"))
    return nothing
end

function _ces_validate_opening(st::CollisionalElectrostaticPIC{D,T}, saved, opening) where {D,T}
    inner = saved.inner
    _espic_validate_species(st.inner, opening.species)
    length(opening.species) == length(inner.species) ||
        throw(ArgumentError("collisional ES opening population count differs"))
    _require_grid_tuple(:source_electric, opening.electric, st.grid)
    closing = [_checkpoint_species(record, Val(D), T) for record in inner.species]
    work = _espic_collection(st.inner)
    fields = (inner.E..., inner.ne, st.inner.E..., st.inner.ne, work.E..., work.ne, work.density)
    populations = (closing..., st.species..., work.staged...)
    for (i, electric) in pairs(opening.electric)
        all(isfinite, electric) ||
            throw(ArgumentError("collisional ES opening electric field must be finite"))
        any(a -> _particle_arrays_mightalias(a, electric), fields) && throw(
            ArgumentError("collisional ES opening field aliases closing or live field storage"),
        )
        any(j -> _particle_arrays_mightalias(opening.electric[j], electric), 1:(i-1)) &&
            throw(ArgumentError("collisional ES opening electric components must be independent"))
        any(
            ps -> _mightalias_particle_storage(electric, ps),
            (opening.species..., populations...),
        ) && throw(ArgumentError("collisional ES opening electric field aliases particles"))
    end
    for (before, after) in zip(opening.species, closing)
        isequal(
            (before.weight, before.id, before.tag, before.q, before.m),
            (after.weight, after.id, after.tag, after.q, after.m),
        ) || throw(ArgumentError("collisional ES source must preserve particle provenance"))
        any(a -> _mightalias_particle_storage(a, before), fields) &&
            throw(ArgumentError("collisional ES opening particles alias closing or live fields"))
        any(ps -> _particle_sets_mightalias(before, ps), populations) &&
            throw(ArgumentError("collisional ES opening and closing particles must be detached"))
    end
    _validate_collisional_rng_pair(opening.rng, saved.rng, "collisional ES opening")
    _validate_collisional_rng_pair(opening.rng, st.rng, "collisional ES opening")
    _validate_collisional_rng_pair(opening.rng, st.candidate_rng, "collisional ES opening")
    return nothing
end

function _ces_validate_accounting_checkpoint(
    st::CollisionalElectrostaticPIC{D,T,S,R},
    s,
) where {D,T,S,R}
    ledger = st.accounting
    saved = s.source_accounting
    _validate_checkpoint_container(saved, (:runs, :initial, :cumulative, :last))
    keys(saved) == (:runs, :initial, :cumulative, :last) &&
        saved.runs isa Vector{_CollisionalESRun{T}} &&
        saved.runs !== ledger.runs &&
        saved.initial isa _CollisionalESBudget &&
        _dyadic_collision_budget(saved.initial) &&
        saved.initial.energy >= 0 &&
        saved.cumulative isa _CollisionalESWork &&
        _ces_valid_work(saved.cumulative) ||
        throw(ArgumentError("collisional ES checkpoint accounting configuration differs"))
    last_dt = _collisional_espic_saved_last_dt(s, st)
    _ces_validate_accounted_clock(saved.runs, s.source_time, s.source_count, last_dt)
    endpoint = _ces_budget(s.inner.species, _ces_field_energy(st.grid, s.inner.E))
    isequal(_ces_budget_op(+, saved.initial, _ces_total_work(saved.cumulative)), endpoint) || throw(
        ArgumentError(
            "collisional ES accounting does not reconcile with closing energy and momentum",
        ),
    )
    if iszero(s.source_count)
        saved.last === nothing && isequal(saved.cumulative, _ces_zero_work()) ||
            throw(ArgumentError("unstepped collisional ES cannot carry source work"))
        return nothing
    end
    saved.last isa _CollisionalESAccepted{D,T,R} && _ces_valid_work(saved.last.work) ||
        throw(ArgumentError("collisional ES checkpoint needs an accepted opening and work"))
    active = _coulomb_active(s.inner.species, s.coulomb_log, T)
    _ces_validate_collision_work(active, saved.cumulative, saved.last.work)
    if isone(s.source_count)
        isequal(saved.last.work, saved.cumulative) ||
            throw(ArgumentError("first collisional ES work must equal its cumulative receipt"))
    end
    _ces_validate_opening(st, s, saved.last.opening)
    return nothing
end

function _ces_replay_accounting!(st, saved)
    last = saved.source_accounting.last
    last === nothing && return nothing
    input = last.opening
    work = _espic_collection(st.inner)
    active = _collisional_active(st.coulomb_log)
    copy!(st.candidate_rng, input.rng)
    rng = saved.split_policy == 2 ? _LegacyCoulombReplay(st.candidate_rng) : st.candidate_rng
    replay = _collisional_espic_verlet_candidate!(
        st,
        work,
        _collisional_espic_saved_last_dt(saved, st),
        active,
        input.species,
        input.electric,
        rng,
    )
    expected = saved.inner
    isequal(replay.work, last.work) &&
        isequal(work.E, expected.E) &&
        isequal(work.ne, expected.ne) &&
        _ec_species_records_equal(expected.species, work.staged) &&
        all(
            name -> isequal(getfield(st.candidate_rng, name), getfield(saved.rng, name)),
            fieldnames(typeof(st.candidate_rng)),
        ) ||
        throw(ArgumentError("collisional ES work, particles, fields or RNG differ from replay"))
    return nothing
end
