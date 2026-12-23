# Plate ledgers retain exact sums of the independently rounded relativistic
# marker receipts. Admit passivity from the physical radical before rounding.
function _ye_capture_physics(st, event::_YeeEMCaptureEvent{T}) where {T}
    st.relativistic || return _ye_capture_physics(event)
    Q = _exact_rational
    velocity = map(Q, event.velocity)
    mass = Q(event.m) * Q(event.weight)
    rest = mass * Q(st.c)^2
    gap = _exact_lorentz_gap(event.velocity..., st.c)
    gap > 0 || throw(ArgumentError("relativistic Yee capture must remain subluminal"))
    gamma2 = inv(gap)
    death_work = event.death_work
    if death_work < 0
        rest > 0 && gamma2 >= (1 - death_work / rest)^2 ||
            throw(ArgumentError("relativistic Yee capture would extract physical wall energy"))
    end
    # Compare Mc²/sqrt(1−β²) − Mc² directly at the final rounding boundary.
    # Rounding γ first would erase the kinetic energy of slow markers.
    kinetic = _round_inverse_root_sum(T, -rest, rest, gap, "relativistic capture kinetic energy")
    impulse = map(velocity) do value
        coefficient = mass * value
        _sqrt_from_exact(T, coefficient^2 * gamma2, Int128(0), RoundNearest, coefficient < 0)
    end
    all(isfinite, (kinetic, impulse...)) || throw(
        ArgumentError("relativistic Yee capture momentum and kinetic energy must round finite"),
    )
    return (charge = Q(event.q) * Q(event.weight), impulse = map(Q, impulse), kinetic = Q(kinetic))
end

function _ye_plan_relativistic_capture!(
    st::YeeElectromagneticPIC{T},
    candidates,
    species,
    fields,
    factors,
    h,
) where {T}
    Q = _exact_rational
    limit = Q(st.g.L[1])
    drift = st._drift_contact !== nothing
    capture, elapsed = nothing, h
    kicks = _ye_half_kicks(st, factors, h / 2)
    for (s, (old, candidate, kick)) in enumerate(zip(species, candidates, kicks)),
        i in eachindex(old.weight)

        x = old.x[1][i]
        velocity = _ye_first_live_kick(st, kick, fields, old, i)
        endpoint = Q(x) + h * Q(velocity[1])
        if 0 < endpoint < limit
            candidate.x[1][i] = _ye_drift_endpoint(T, endpoint, limit)
        else
            capture === nothing || throw(
                ArgumentError("relativistic Yee capture requires a single exit in the interval"),
            )
            side = endpoint <= 0 ? 1 : 2
            wall = side == 1 ? zero(limit) : limit
            elapsed = (wall - Q(x)) / Q(velocity[1])
            0 < elapsed <= h && (drift || elapsed == h) || throw(
                ArgumentError("relativistic Yee terminal capture requires exact endpoint contact"),
            )
            capture = s, i, side
            candidate.x[1][i] = side == 1 ? zero(T) : st.g.L[1]
        end
        for component = 1:3
            candidate.v[component][i] = velocity[component]
        end
    end
    return capture, elapsed
end

function _ye_relativistic_capture_candidate(
    st::YeeElectromagneticPIC{T},
    species,
    opening_fields,
    previous::_YeeEMCaptureLedger{T},
    layer_history,
    tau::T,
    time::T,
    step;
    stage = _yl_make_stage(species, species, T),
    fields = YeeFields(st.g),
    impulse = map(a -> similar(a), fields.E),
    workspace = YeeChargeWorkspace(st.g),
    damped = nothing,
) where {T}
    _ye_admit_rest(st, species, tau)
    g, Q = st.g, _exact_rational
    h = Q(tau)
    z = zero(_YeeLayerQ)
    oldfield = _yee_layer_energy(opening_fields, st)
    if layer_history === nothing
        before, damping, first_loss = opening_fields, nothing, (z, z)
    else
        damping = _ye_layer_damping_factors(st, tau)
        before = damped === nothing ? YeeFields(g) : damped
        first_loss = _ye_layer_damp!(before, opening_fields, st, damping)
    end
    factors = [_boris_exact_factor(_validated_boris_factor(ps)) for ps in species]
    capture, elapsed =
        _ye_plan_relativistic_capture!(st, stage.candidates, species, before, factors, h)
    drifting = st._drift_contact !== nothing
    next_stage, event, outgoing, contact = stage, nothing, nothing, nothing
    if drifting && capture !== nothing
        flight = _ye_drift_capture!(
            st,
            species,
            stage,
            before,
            capture,
            elapsed,
            h;
            output = fields,
            impulse,
            workspace,
        )
        next_stage, fields, event, outgoing, contact =
            flight.stage, flight.fields, flight.event, flight.physics, flight.contact
        transport = _ye_contact_work(contact)
    else
        start = [ps.x[1] for ps in species]
        finish = [ps.x[1] for ps in stage.candidates]
        _ye_drift_impulse!(st, species, stage.candidates, start, finish, h, impulse, workspace)
        _yee_candidate_step!(fields, before, g, tau, st.c, impulse)
        _ye_validate_fields(st, fields)
        transport = _yee_source_work_rational(before.E, fields.E, impulse, g.dx[1])
    end
    _ye_finish_live_kick!(st, next_stage.candidates, fields, factors, h / 2)
    losses = if damping === nothing
        first_loss
    else
        map(+, first_loss, _ye_layer_damp!(fields, fields, st, damping))
    end
    if !drifting && capture !== nothing
        electric = fields.E[1]
        next_stage, event, outgoing =
            _ye_stage_capture!(st, species, stage, capture; electric, impulse, workspace)
    end
    death_work = event === nothing ? z : event.death_work
    received = outgoing === nothing ? z : outgoing.kinetic + death_work
    exact_work = transport + death_work
    work = _from_exact(T, exact_work)
    newfield = _yee_layer_energy(fields, st)
    delta = newfield - oldfield
    defect, physical =
        _ye_relativistic_energy_histories(st, species, next_stage.candidates, delta, work)
    loss = sum(losses)
    history = _ye_next_capture_ledger(
        previous,
        event,
        outgoing,
        transport,
        oldfield,
        delta + exact_work + loss,
        Q(physical) + received + loss,
    )
    right = _ye_capture_right(st, history, nothing)
    _ye_validate_capture_ledger(
        st,
        history,
        next_stage.candidates,
        right,
        time,
        step,
        tau,
        work,
        physical,
        loss,
        newfield;
        inflow = nothing,
    )
    drifting && _ye_validate_drift_contact(st, contact, history, tau)
    next_layer = if layer_history === nothing
        nothing
    else
        ledger = _ye_next_layer_ledger(layer_history, losses, exact_work, oldfield, newfield)
        _ye_validate_layer_ledger(st, ledger, newfield, time, step, tau, work)
        ledger
    end
    return (;
        stage = next_stage,
        fields,
        impulse,
        history,
        right,
        contact,
        layer = next_layer,
        work,
        defect,
        physical,
    )
end

function _ye_validate_relativistic_capture_source(
    st,
    fields,
    species,
    capture,
    layer_history,
    time,
    step,
    dt,
    work,
    physical,
)
    field = _yee_layer_energy(fields, st)
    loss = zero(_YeeLayerQ)
    (layer_history === nothing) == (st._layer === nothing) ||
        throw(ArgumentError("relativistic Yee capture source has a different layer phase"))
    if layer_history !== nothing
        _ye_validate_layer_ledger(st, layer_history, field, time, step, dt, work)
        layer_history.last_defect == capture.last_field_defect ||
            throw(ArgumentError("relativistic Yee opening layer and particle field budgets differ"))
        loss = sum(layer_history.last_face_loss)
    end
    right = _ye_capture_right(st, capture, nothing)
    _ye_validate_capture_ledger(
        st,
        capture,
        species,
        right,
        time,
        step,
        dt,
        work,
        physical,
        loss,
        field;
        inflow = nothing,
    )
    return right
end

function _ye_step_relativistic_capture!(
    st::YeeElectromagneticPIC{T},
    species,
    tau,
    time,
    step,
) where {T}
    capture, opening_store = st._capture, st._capture_opening
    capture !== nothing && opening_store !== nothing ||
        throw(ArgumentError("relativistic Yee capture requires both history stores"))
    previous = capture[]::_YeeEMCaptureLedger{T}
    layer = st._layer
    previous_layer = layer === nothing ? nothing : layer.ledger[]
    right = _ye_validate_relativistic_capture_source(
        st,
        st.fields,
        species,
        previous,
        previous_layer,
        st.time[],
        st.step[],
        st.last_dt[],
        st.last_work[],
        st.last_physical_energy_change[],
    )
    right == st.right_plate_charge[] ||
        throw(ArgumentError("relativistic Yee capture source has inconsistent stored plate charge"))
    st._drift_contact === nothing ||
        _ye_validate_drift_contact(st, st._drift_contact[], previous, st.last_dt[])
    candidate = _ye_relativistic_capture_candidate(
        st,
        species,
        st.fields,
        previous,
        previous_layer,
        tau,
        time,
        step;
        stage = st._stage[],
        fields = st._candidate,
        impulse = st._impulse,
        workspace = st._charge_workspace,
        damped = layer === nothing ? nothing : layer.before,
    )
    opening_species = _ElectrostaticHostParticle{1,T}[]
    _pic_prepare_species_stages!(opening_species, species)
    opening = _YeeEMRelativisticCaptureOpening(
        st.time[],
        deepcopy(st.fields),
        opening_species,
        previous,
        previous_layer,
        st.last_work[],
        st.last_physical_energy_change[],
    )
    # The captured path can only shorten a population. All received
    # fields, particles, both receipts and the next clock are complete.
    if candidate.history.last_event === nothing
        for (ps, prepared) in zip(species, candidate.stage.candidates)
            copyto!(ps.x[1], prepared.x[1])
            foreach(copyto!, ps.v, prepared.v)
        end
    else
        for (ps, prepared) in zip(species, candidate.stage.candidates)
            for (out, input) in zip(_yl_particle_arrays(ps), _yl_particle_arrays(prepared))
                resize!(out, length(input))
                copyto!(out, input)
            end
        end
        st._stage[] = candidate.stage
    end
    foreach(copyto!, st.fields.E, candidate.fields.E)
    foreach(copyto!, st.fields.B, candidate.fields.B)
    foreach(copyto!, st.last_impulse, candidate.impulse)
    st.right_plate_charge[] = candidate.right
    capture[] = candidate.history
    opening_store[] = opening
    st._drift_contact === nothing || (st._drift_contact[] = candidate.contact)
    layer === nothing || (layer.ledger[] = candidate.layer)
    st.time[], st.step[], st.last_dt[] = time, step, tau
    st.last_work[], st.last_modified_energy_defect[], st.last_physical_energy_change[] =
        candidate.work, candidate.defect, candidate.physical
    return st
end
