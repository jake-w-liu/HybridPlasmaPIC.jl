function _aoh_saved_flux_counts(s, config)
    ledger = s.outflow
    n = length(config.counts)
    ledger isa _AOHFluxLedger &&
        length(ledger.initial) == n &&
        length(ledger.cumulative.exits) == n ||
        throw(ArgumentError("CUDA axial outflow checkpoint ledger layout differs"))
    if s.step == 0
        ledger.latest === nothing ||
            throw(ArgumentError("unstepped CUDA axial checkpoint carries outflow"))
        return config.counts, config.counts
    end
    latest = ledger.latest
    latest !== nothing &&
        length(latest.before) == length(latest.after) == length(latest.loss.exits) == n ||
        throw(ArgumentError("CUDA axial outflow checkpoint latest population layout differs"))
    return map(x -> x.count, latest.after), map(x -> x.count, latest.before)
end

function _aoh_check_outflow_exchange(exchange, factors)
    Q = _CH._exact_rational
    q, m = map(Q, factors)
    _CH._open_hall_finite_scalars(values(exchange))
    0 <= exchange.count <= _CH_INDEX_LIMIT &&
        exchange.weight >= 0 &&
        exchange.mass == m * exchange.weight &&
        exchange.charge == q * exchange.weight &&
        exchange.kinetic >= 0 &&
        (!iszero(exchange.count) || exchange == _aoh_zero_exchange()) || throw(
        ArgumentError("CUDA axial outflow checkpoint inventory is outside its physical domain"),
    )
    return nothing
end

function _aoh_check_outflow_sides(pair, factors, absorbing)
    for (i, exchange) in enumerate(pair)
        _aoh_check_outflow_exchange(exchange, factors)
        (absorbing[i] || exchange == _aoh_zero_exchange()) &&
            (i == 1 ? exchange.momentum[1] <= 0 : exchange.momentum[1] >= 0) ||
            throw(ArgumentError("CUDA axial outflow checkpoint has an inadmissible face receipt"))
    end
    return nothing
end

function _aoh_check_outflow_provenance(config, rows, step)
    reservoirs = _aoh_reservoirs(config)
    for (s, row) in enumerate(rows)
        seed = config.counts[s]
        previous = (0, 0, 0)
        faces = reservoirs === nothing ? (nothing, nothing) : reservoirs.faces[s]
        delivered = map(face -> _aoh_delivered(face, step), faces)
        for (id, weight, tag) in zip(row.id, row.weight, row.tag)
            (id >> _CH._PARTICLE_ID_INDEX_BITS) == UInt64(s - 1) ||
                throw(ArgumentError("CUDA axial outflow checkpoint particle namespace differs"))
            index = Int(id & _CH._PARTICLE_ID_MAX_INDEX)
            event = if 1 <= index <= seed
                (0, 0, index)
            else
                side = index <= seed + _aoh_stock(faces[1]) ? 1 : 2
                face = faces[side]
                face === nothing &&
                    throw(ArgumentError("CUDA axial checkpoint has an unassigned source ID"))
                ordinal = index - face.base
                1 <= ordinal <= delivered[side] &&
                    isequal(weight, face.weight) &&
                    tag == face.tag || throw(
                    ArgumentError(
                        "CUDA axial outflow checkpoint retained a future or invalid source ordinal",
                    ),
                )
                (Int(ceil(BigInt, ordinal / face.increment)), side, ordinal)
            end
            previous < event || throw(
                ArgumentError(
                    "CUDA axial outflow checkpoint IDs are duplicated or subvert stable order",
                ),
            )
            previous = event
        end
    end
    return nothing
end

function _aoh_outflow_opening_rows(s, config)
    return [
        (
            x = (orbit.x,),
            v = orbit.v,
            weight = orbit.weight,
            id = orbit.id,
            tag = orbit.tag,
            q = config.scalars[i][1],
            m = config.scalars[i][2],
        ) for (i, orbit) in enumerate(s.opening_ions)
    ]
end

# Lost particles no longer carry their source ordinals. Recover the possible
# batch sizes from threshold crossings, skipping all idle intervals.
function _aoh_check_outflow_births(reservoirs, step)
    faces = [f for pair in reservoirs.faces for f in pair if f !== nothing]
    maximum_batch = sum(f -> min(f.stock, ceil(BigInt, f.increment)), faces)
    limit = min(reservoirs.max_births, reservoirs.max_particles)
    maximum_batch <= limit && return nothing
    accepted = 0
    while accepted < step
        next_step = big(step) + 1
        for face in faces
            delivered = _aoh_delivered(face, accepted)
            delivered == face.stock && continue
            event = ceil(BigInt, (delivered + 1) / face.increment)
            next_step = min(next_step, event)
        end
        next_step > step && break
        accepted = Int(next_step)
        batch = sum(f -> _aoh_delivered(f, accepted) - _aoh_delivered(f, accepted - 1), faces)
        batch <= limit || throw(
            ArgumentError("CUDA axial outflow checkpoint exceeds a historical emission budget"),
        )
    end
    return nothing
end

function _aoh_validate_outflow_host(s, config)
    ledger = s.outflow
    cumulative = ledger.cumulative
    absorbing = config.ion_outflow.absorbing
    for (i, initial) in enumerate(ledger.initial)
        _aoh_check_outflow_exchange(initial, config.scalars[i])
        initial.count == config.counts[i] ||
            throw(ArgumentError("CUDA axial outflow checkpoint initial count differs"))
        _aoh_check_outflow_sides(cumulative.exits[i], config.scalars[i], absorbing)
    end
    _CH._open_hall_finite_scalars(cumulative.kicked)
    _CH._open_hall_finite_scalars(values(cumulative.balance))
    _aoh_check_outflow_provenance(config, s.species, s.step)
    if s.step == 0
        cumulative == _aoh_zero_flux_history(length(config.counts)) ||
            throw(ArgumentError("unstepped CUDA axial checkpoint contains accumulated exits"))
        return nothing
    end

    latest = ledger.latest
    loss = latest.loss
    supplied = _aoh_population_counts(config, s.step)
    prior_supply = _aoh_population_counts(config, s.step - 1)
    reservoirs = _aoh_reservoirs(config)
    if reservoirs !== nothing
        for rows in (latest.before, latest.after)
            sum(x -> x.count, rows) <= reservoirs.max_particles || throw(
                ArgumentError("CUDA axial outflow checkpoint inventory exceeds max_particles"),
            )
        end
        _aoh_check_outflow_births(reservoirs, s.step)
    end
    for side = 1:2
        absorbing[side] &&
            !iszero(s.cumulative.ions.wall_impulse[side]) &&
            throw(ArgumentError("CUDA axial absorbing face cannot carry specular impulse"))
    end
    for i in eachindex(config.counts)
        factor = config.scalars[i]
        before, after = latest.before[i], latest.after[i]
        _aoh_check_outflow_exchange(before, factor)
        _aoh_check_outflow_exchange(after, factor)
        _aoh_check_outflow_sides(loss.exits[i], factor, absorbing)
        prior = map((a, b) -> _aoh_add(a, _aoh_negative(b)), cumulative.exits[i], loss.exits[i])
        _aoh_check_outflow_sides(prior, factor, absorbing)
        supplied[i] - sum(e -> e.count, cumulative.exits[i]) == after.count &&
            prior_supply[i] - sum(e -> e.count, prior) == before.count ||
            throw(ArgumentError("CUDA axial outflow checkpoint does not close the species counts"))
    end
    _CH._open_hall_finite_scalars(loss.kicked)
    _CH._open_hall_finite_scalars(values(loss.balance))
    after = _aoh_flux_total(latest.after)
    births = _aoh_flux_births(config, s.step)
    prior_births = _aoh_flux_births(config, s.step - 1)
    latest_balance = _aoh_flux_balance(
        _aoh_flux_total(latest.before),
        after,
        _aoh_add(births, _aoh_negative(prior_births)),
        _aoh_flux_exit_total(loss.exits),
        loss.kicked,
        s.last.ions,
    )
    total_balance = _aoh_flux_balance(
        _aoh_flux_total(ledger.initial),
        after,
        births,
        _aoh_flux_exit_total(cumulative.exits),
        cumulative.kicked,
        s.cumulative.ions,
    )
    iszero(latest_balance.count) &&
        iszero(total_balance.count) &&
        latest_balance == loss.balance &&
        total_balance == cumulative.balance &&
        (s.step != 1 || (ledger.initial == latest.before && cumulative == loss)) ||
        throw(ArgumentError("CUDA axial outflow checkpoint balance does not close"))
    opening_rows = _aoh_outflow_opening_rows(s, config)
    _aoh_check_outflow_provenance(config, opening_rows, s.step - 1)
    return nothing
end

function _aoh_restore_outflow!(st, saved, opening, particles, motion)
    work = _aoh_flux_next_work(st.flux, particles)
    if saved.step == 0
        init = _aoh_flux_populations!(st, work, particles)
        isequal(init, saved.outflow.initial) || throw(
            ArgumentError("CUDA axial outflow checkpoint initial inventory differs from replay"),
        )
        orbits = [_aoh_orbit(length(ps.weight)) for ps in particles]
        meta = _aoh_empty_open_metadata(length(particles))
        return orbits, _AOHFluxState(work, meta, saved.outflow)
    end

    opening_particles = _aoh_upload_particles(_aoh_outflow_opening_rows(saved, st.config))
    orbits = [_AOHOrbit(ps.x[1], ps.v) for ps in opening_particles]
    opener = map(work, motion, opening_particles) do f, m, ps
        n = length(ps.weight)
        return (
            flux = length(f.side) == n ? f : _aoh_flux_work(n),
            motion = length(m.x) == n ? m : _aoh_motion(n),
        )
    end
    old_flux = map(w -> w.flux, opener)
    old_motion = map(w -> w.motion, opener)
    _aoh_complete_fields!(st, st.candidate, opening)
    ions = _aoh_advance_ions!(
        st,
        opening_particles,
        st.candidate.E,
        st.candidate.B,
        nothing,
        old_motion,
        old_flux,
    )
    isequal(ions, saved.last.ions) ||
        throw(ArgumentError("CUDA axial outflow checkpoint ion work differs from replay"))
    replay, retained = _aoh_candidate_populations(
        st,
        opening_particles,
        old_motion,
        _aoh_birth_plan(st.config, saved.step),
        old_flux,
    )
    _aoh_compare_particles!(st, replay, particles)
    before = _aoh_flux_populations!(st, old_flux, opening_particles)
    latest = _aoh_flux_receipt!(
        st,
        old_flux,
        work,
        opening_particles,
        old_motion,
        replay,
        retained,
        before,
        ions,
        saved.step,
    )
    isequal(latest, saved.outflow.latest) || throw(
        ArgumentError("CUDA axial outflow checkpoint wall exits or balances differ from replay"),
    )
    meta = Union{Nothing,_AOHMetadata}[_aoh_metadata(ps) for ps in opening_particles]
    return orbits, _AOHFluxState(work, meta, saved.outflow)
end
