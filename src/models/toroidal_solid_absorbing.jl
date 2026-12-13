function _tse_absorbing_policy(boundary, input, facets)
    if boundary !== :absorbing
        input === nothing ||
            throw(ArgumentError("solid toroidal facet mask requires particle_boundary=:absorbing"))
        return nothing
    end
    input === nothing && return ntuple(_ -> true, facets)
    input isa Union{Tuple,AbstractVector} &&
        length(input) == facets &&
        all(value -> value isa Bool, input) || throw(
        ArgumentError("solid toroidal absorbing facets require a Boolean mask in facet order"),
    )
    input isa AbstractVector && Base.require_one_based_indexing(input)
    return ntuple(i -> input[i]::Bool, facets)
end

function _tse_absorption_contact(::Type{T}, mesh, walls, leg, root, face, point, ell) where {T}
    Q = _exact_rational
    wall = walls[face]
    incoming = _tse_restitution_incident(T, wall, leg, root)
    wall[1] * incoming[1] + wall[2] * incoming[2] > 0 ||
        throw(ArgumentError("solid toroidal captured velocity has no strictly outward incidence"))
    anchor = _tse_specular_anchor(mesh, walls, leg, root, face)
    _tse_admitted_flight(walls, leg.D, leg.z, leg.w, anchor.time) ||
        throw(ArgumentError("solid toroidal absorption follows an inadmissible flight"))
    R = Q(mesh.R0) + anchor.point[1]
    velocity = (incoming..., ell / R)
    rounding = (sum(abs2, velocity) - leg.u^2 - leg.w^2 - leg.vphi^2) / 2
    turn = _tse_drift_turn(T, point[3], leg.R + anchor.time * leg.u, anchor.time * leg.vphi)
    return (; anchor, velocity, turn, rounding)
end

function _tse_zero_absorption_facet()
    z = zero(_CompositeQ)
    return _TSEAbsorptionFacet((0, z, z, (z, z), z, (z, z, z), z, z))
end

function _tse_add_absorption_facet(a::_TSEAbsorptionFacet, b::_TSEAbsorptionFacet, sign = 1)
    return _TSEAbsorptionFacet((
        Base.checked_add(a.count, sign * b.count),
        a.charge + sign * b.charge,
        a.absolute_charge + sign * b.absolute_charge,
        map((x, y) -> x + sign * y, a.surface_charge, b.surface_charge),
        a.mass + sign * b.mass,
        map((x, y) -> x + sign * y, a.impulse, b.impulse),
        a.angular_impulse + sign * b.angular_impulse,
        a.kinetic + sign * b.kinetic,
    ))
end

_tse_absorption_energy(facets) = sum(row -> row.kinetic, facets; init = zero(_CompositeQ))
_tse_absorption_torque(facets) = sum(row -> row.angular_impulse, facets; init = zero(_CompositeQ))

function _tse_absorbed_source(st, population, slot)
    Q = _exact_rational
    weight = Q(st._weights[population][slot])
    charge, mass = map(Q, st._factors[population])
    return weight * charge, weight * mass
end

function _tse_collector_nodal_charge(mesh, face, point, charge)
    a, b = _tse_wall_edge(mesh, face)
    edge = map(-, b, a)
    fraction = _tsm_dot(map(-, point, a), edge) / sum(abs2, edge)
    0 < fraction < 1 && map((x, d) -> x + fraction * d, a, edge) == point ||
        throw(ArgumentError("solid toroidal collector point is outside its facet interior"))
    return charge * (1 - fraction), charge * fraction
end

function _tse_absorption_surface(facets)
    surface = zeros(_CompositeQ, length(facets))
    for (face, row) in enumerate(facets)
        surface[face] += row.surface_charge[1]
        surface[mod1(face + 1, length(facets))] += row.surface_charge[2]
    end
    return surface
end

function _tse_absorption_tally(st, removed)
    facets = fill(_tse_zero_absorption_facet(), length(st._walls))
    for hit in removed
        charge, mass = _tse_absorbed_source(st, hit.population, hit.slot)
        face = hit.facet
        surface = _tse_collector_nodal_charge(st.mesh, face, hit.meridian, charge)
        row = _TSEAbsorptionFacet((
            1,
            charge,
            abs(charge),
            surface,
            mass,
            map(v -> mass * v, hit.velocity),
            mass * hit.ell,
            mass * sum(abs2, hit.velocity) / 2,
        ))
        facets[face] = _tse_add_absorption_facet(facets[face], row)
    end
    return facets, _tse_absorption_surface(facets)
end

function _tse_advance_absorbing(
    st::ToroidalSolidElectrostaticPIC{T},
    old,
    angular,
    slots,
    provenance,
    duration;
    thermal_step::Int = 0,
) where {T}
    Q = _exact_rational
    h = Q(duration)
    half = h / 2
    motion = deepcopy(old.motion)
    next_angular = map(copy, angular)
    live_slots = map(copy, slots)
    initial = _tse_kinetic(st, motion, angular, slots)
    opening = _tse_kick!(st, motion, _tse_gradient(st.mesh, old.potential), half, slots)
    after_kick = _tse_kinetic(st, motion, angular, slots)
    events = _TSEAbsorbedMarker{T}[]
    thermal = st._thermal_wall
    thermal === nothing ||
        thermal_step > 0 ||
        throw(ArgumentError("solid toroidal thermal collection requires its accepted step address"))
    thermal_events = thermal === nothing ? nothing : _TSEThermoCollectorContact{T}[]
    transfers = _tse_empty_restitution(st)
    transport = zeros(_CompositeQ, length(old.charge))
    contacts = 0
    collection_rounding =
        rounding = time_width = meridian_error = omitted = endpoint_snap = zero(_CompositeQ)
    absorbers = st._absorbing_facets::Tuple{Vararg{Bool}}
    for (population, row) in enumerate(motion)
        kept = 0
        q, mass = map(Q, st._factors[population])
        seed = provenance[population]
        for i in eachindex(row.radial)
            slot = slots[population][i]
            material = if thermal === nothing
                nothing
            else
                (;
                    thermal,
                    step = thermal_step,
                    population,
                    slot,
                    particle_mass = mass,
                    mass = Q(st._weights[population][slot]) * mass,
                    transfers = transfers::Vector{_TSETangentialFacet},
                    events = thermal_events::Vector{_TSEThermoCollectorContact{T}},
                    id = seed.id[slot],
                    tag = seed.tag[slot],
                )
            end
            point, radial, axial, wall = _tse_specular_drift(
                st.mesh,
                st._walls,
                _tse_point(row, i),
                row.radial[i],
                row.axial[i],
                angular[population][i],
                h,
                st.max_wall_contacts,
                material;
                absorbers,
            )
            if !iszero(wall.count)
                contacts = Base.checked_add(contacts, wall.count)
                rounding += Q(st._weights[population][slot]) * mass * wall.work
                time_width = max(time_width, wall.time_width)
                meridian_error = max(meridian_error, wall.position_bound)
                omitted = max(omitted, wall.omitted)
                endpoint_snap = max(endpoint_snap, wall.endpoint_snap)
            end
            hit = get(wall, :absorbed, nothing)
            if hit === nothing
                kept += 1
                for d = 1:3
                    row.x[d][kept] = point[d]
                end
                row.radial[kept], row.axial[kept] = radial, axial
                next_angular[population][kept] = wall.ell
                live_slots[population][kept] = slot
            else
                push!(
                    events,
                    _TSEAbsorbedMarker{T}((
                        population,
                        slot,
                        seed.id[slot],
                        seed.tag[slot],
                        values(hit)...,
                    )),
                )
                weight = Q(st._weights[population][slot])
                _tsm_deposit_marker!(transport, st.mesh, hit.meridian, q * weight)
                if thermal !== nothing
                    haskey(wall, :collection_rounding) ||
                        throw(ArgumentError("mixed collector lacks collection rounding"))
                    collection_rounding += mass * weight * wall.collection_rounding
                end
            end
        end
        for array in
            (row.x..., row.radial, row.axial, next_angular[population], live_slots[population])
            resize!(array, kept)
        end
    end
    facets, surface = _tse_absorption_tally(st, events)
    after_drift = _tse_kinetic(st, motion, next_angular, live_slots)
    next = _tse_refresh(st, motion, live_slots)
    # For each nodal hat, the weak integrated trajectory current equals its
    # endpoint change. Absorption transfers the terminal endpoint hat to the
    # grounded wall inventory, while the field solve uses only live charge.
    for i in eachindex(transport, next.charge, old.charge)
        collected = i > st.mesh.free ? surface[i-st.mesh.free] : zero(_CompositeQ)
        transport[i] == collected ||
            throw(ArgumentError("solid toroidal absorption violates nodal charge continuity"))
        transport[i] += next.charge[i] - old.charge[i]
    end
    iszero(sum(transport)) || throw(
        ArgumentError("solid toroidal absorption changed total particle plus collected charge"),
    )
    closing = _tse_kick!(st, motion, _tse_gradient(st.mesh, next.potential), half, live_slots)
    final = _tse_kinetic(st, motion, next_angular, live_slots)
    ideal = opening + closing
    kick_rounding = after_kick - initial + final - after_drift - ideal
    wall_work = -_tse_absorption_energy(facets) - _tse_wall_heat(transfers)
    drift_rounding = after_drift - after_kick - rounding - wall_work
    base = _TSEStepReport((
        (initial, old.field.energy),
        (final, next.field.energy),
        ideal,
        kick_rounding,
        drift_rounding,
        next.field.energy - old.field.energy,
        wall_work,
    ))
    walls = _TSEWallReport((contacts, rounding, time_width, meridian_error, omitted, endpoint_snap))
    report = if thermal === nothing
        _TSEAbsorptionStepReport{T}((base, walls, h, events, facets, surface, transport))
    else
        transfers isa Vector{_TSETangentialFacet} ||
            throw(ArgumentError("thermal collector requires tangential facet receipts"))
        thermal_events === nothing && throw(ArgumentError("missing thermal collector events"))
        _TSEThermoCollectorStepReport{T}((
            base,
            walls,
            h,
            events,
            facets,
            surface,
            transport,
            transfers,
            thermal_events,
            collection_rounding,
        ))
    end
    return next, next_angular, live_slots, report
end

_tse_absorption_slots(::Nothing) = nothing
_tse_absorption_slots(state::_TSEAbsorptionState) = state.slots

_tse_total_wall_energy(rounding, transfers, ::Nothing) = _tse_wall_energy(rounding, transfers)
_tse_total_wall_energy(rounding, transfers, state::_TSEAbsorptionState) =
    _tse_wall_energy(rounding, transfers) - _tse_absorption_energy(state.facets)

function _tse_init_absorption(st, angular)
    return _TSEAbsorptionState(
        [collect(eachindex(w)) for w in st._weights],
        nothing,
        nothing,
        _TSEProvenance[(id = copy(p.id), tag = copy(p.tag)) for p in st.owners],
        fill(_tse_zero_absorption_facet(), length(st._walls)),
        zeros(_CompositeQ, length(st._walls)),
        _tse_angular_momentum(st, angular),
    )
end

function _tse_validate_absorption_slots(st, slots)
    slots isa Vector{Vector{Int}} && length(slots) == length(st._weights) ||
        throw(ArgumentError("solid toroidal absorption lacks the original slot map"))
    for (row, weights) in zip(slots, st._weights)
        previous = 0
        for slot in row
            previous < slot <= length(weights) ||
                throw(ArgumentError("solid toroidal absorption slot order or range differs"))
            previous = slot
        end
    end
    return nothing
end

function _tse_check_absorption_provenance(state::_TSEAbsorptionState, records)
    length(state.slots) == length(records) ||
        throw(ArgumentError("solid toroidal absorption provenance populations differ"))
    for (slots, seed, record) in zip(state.slots, state.seed_provenance, records)
        length(record.id) == length(record.tag) == length(slots) && all(
            i -> record.id[i] == seed.id[slots[i]] && record.tag[i] == seed.tag[slots[i]],
            eachindex(slots),
        ) || throw(ArgumentError("solid toroidal absorption changed an original marker ID or tag"))
    end
    return nothing
end

function _tse_check_absorption_facet(st, face, row::_TSEAbsorptionFacet)
    nr, nz, _ = st._walls[face]
    normal_impulse = nr * row.impulse[1] + nz * row.impulse[2]
    numerics = (
        row.charge,
        row.absolute_charge,
        row.surface_charge...,
        row.mass,
        row.impulse...,
        row.angular_impulse,
        row.kinetic,
    )
    row.count >= 0 &&
        all(_sce_q_finite, numerics) &&
        row.mass >= 0 &&
        row.kinetic >= 0 &&
        row.absolute_charge >= sum(abs, row.surface_charge) &&
        sum(row.surface_charge) == row.charge &&
        sum(abs2, row.impulse) <= 2 * row.mass * row.kinetic &&
        (iszero(row.mass) ? all(iszero, numerics) : normal_impulse > 0) &&
        (!iszero(row.count) || row == _tse_zero_absorption_facet()) &&
        (st._absorbing_facets[face] || iszero(row.count)) ||
        throw(ArgumentError("solid toroidal collected facet receipt is inadmissible"))
    return nothing
end

function _tse_check_absorption_inventory(st, slots, facets)
    lost = BigInt(0)
    charge = absolute_charge = mass = zero(_CompositeQ)
    for (population, weights) in enumerate(st._weights)
        row = slots[population]
        next = 1
        for slot in eachindex(weights)
            if next <= length(row) && row[next] == slot
                next += 1
                continue
            end
            q, m = _tse_absorbed_source(st, population, slot)
            lost += 1
            charge += q
            absolute_charge += abs(q)
            mass += m
        end
    end
    lost == sum(row -> BigInt(row.count), facets) &&
        charge == sum(row -> row.charge, facets) &&
        absolute_charge == sum(row -> row.absolute_charge, facets) &&
        mass == sum(row -> row.mass, facets) || throw(
        ArgumentError("solid toroidal lost marker inventory differs from collected charge or mass"),
    )
    return nothing
end

function _tse_check_absorption_transition(st, phase, opening, angular, state, report, last_dt)
    slots = state.slots
    opening_slots = state.opening_slots
    opening_ell = state.opening_ell
    opening_slots === nothing &&
        throw(ArgumentError("solid toroidal collector replay needs the opening slots"))
    opening_ell === nothing &&
        throw(ArgumentError("solid toroidal collector replay needs the opening momenta"))
    _tse_validate_absorption_slots(st, opening_slots)
    _tse_angular_storage(st, opening_ell, opening_slots)
    report isa _tse_report_type(st) &&
        report.duration == _exact_rational(last_dt) &&
        length(report.absorbed) <= report.specular.contacts ||
        throw(ArgumentError("solid toroidal latest absorption receipt lacks its contact phase"))

    mixed = report isa _TSEThermoCollectorStepReport
    thermal = if mixed
        (counts = zeros(Int, length(st._walls)), torque = zeros(_CompositeQ, length(st._walls)))
    end
    event = sample = 1
    for (population, old_slots) in enumerate(opening_slots)
        next = 1
        for (i, slot) in enumerate(old_slots)
            ell = opening_ell[population][i]
            ordinal, elapsed = 0, zero(_CompositeQ)
            if thermal !== nothing
                ell, sample, ordinal, elapsed = _tse_mixed_thermal_lineage!(
                    thermal.counts,
                    thermal.torque,
                    st,
                    report,
                    state.seed_provenance[population],
                    population,
                    slot,
                    ell,
                    sample,
                )
            end
            if next <= length(slots[population]) && slots[population][next] == slot
                angular[population][next] == ell || throw(
                    ArgumentError(
                        "solid toroidal survivor angular momentum differs from its contact history",
                    ),
                )
                next += 1
                continue
            end
            event <= length(report.absorbed) ||
                throw(ArgumentError("solid toroidal deleted marker lacks a collector contact"))
            hit = report.absorbed[event]
            (hit.population, hit.slot) == (population, slot) ||
                throw(ArgumentError("solid toroidal deleted marker differs from the contact order"))
            seed = state.seed_provenance[population]
            hit.id == seed.id[slot] &&
                hit.tag == seed.tag[slot] &&
                1 <= hit.facet <= length(st._walls) &&
                st._absorbing_facets[hit.facet] &&
                1 <= hit.ordinal <= min(st.max_wall_contacts, report.specular.contacts) &&
                all(
                    _sce_q_finite,
                    (hit.elapsed, hit.time_width, hit.meridian..., hit.velocity..., hit.ell),
                ) &&
                0 <= hit.time_width <= report.specular.max_time_width &&
                0 <= hit.elapsed <= hit.elapsed + hit.time_width <= report.duration &&
                isfinite(hit.turn) &&
                0 <= hit.turn < 1 &&
                hit.ell == ell &&
                (
                    !mixed ||
                    (hit.ordinal == ordinal + 1 && (iszero(ordinal) || hit.elapsed > elapsed))
                ) ||
                throw(ArgumentError("solid toroidal deleted marker contact or identity differs"))
            _tse_certify_anchor(st.mesh, st._walls, hit.facet, hit.meridian)
            nr, nz, _ = st._walls[hit.facet]
            R = _exact_rational(st.mesh.R0) + hit.meridian[1]
            R * hit.velocity[3] == hit.ell && nr * hit.velocity[1] + nz * hit.velocity[2] > 0 ||
                throw(ArgumentError("solid toroidal deleted marker contact velocity differs"))
            event += 1
        end
        next == length(slots[population]) + 1 || throw(
            ArgumentError(
                "solid toroidal absorption acquired a marker outside the opening inventory",
            ),
        )
    end
    event == length(report.absorbed) + 1 ||
        throw(ArgumentError("solid toroidal absorption has unassigned collector contacts"))
    if thermal !== nothing
        sample == length(report.thermal_contacts) + 1 && all(
            i ->
                thermal.counts[i] == report.restitution[i].contacts &&
                    thermal.torque[i] == report.restitution[i].angular_impulse,
            eachindex(thermal.counts),
        ) || throw(
            ArgumentError("solid toroidal thermal contact lineage differs from its facet receipts"),
        )
    end

    expected_facets, expected_surface = _tse_absorption_tally(st, report.absorbed)
    transfers = get(report, :restitution, nothing)
    report.facets == expected_facets &&
        report.surface_charge == expected_surface &&
        report.base.wall_work ==
        -_tse_absorption_energy(expected_facets) - _tse_wall_heat(transfers) ||
        throw(ArgumentError("solid toroidal latest absorption tally or signed work differs"))
    _tse_angular_momentum(st, opening_ell, opening_slots) ==
    _tse_angular_momentum(st, angular, slots) +
    _tse_absorption_torque(expected_facets) +
    _tse_wall_angular_impulse(transfers) ||
        throw(ArgumentError("solid toroidal absorption changed the live-plus-wall axial momentum"))
    prior = map((a, b) -> _tse_add_absorption_facet(a, b, -1), state.facets, expected_facets)
    for (face, row) in enumerate(prior)
        _tse_check_absorption_facet(st, face, row)
    end
    _tse_check_absorption_inventory(st, opening_slots, prior)
    transport = report.weak_charge_transport
    length(transport) == length(phase.charge) ||
        throw(ArgumentError("solid toroidal absorption weak charge transport size differs"))
    for i in eachindex(transport)
        collected = i > st.mesh.free ? expected_surface[i-st.mesh.free] : zero(_CompositeQ)
        transport[i] == phase.charge[i] + collected - opening.charge[i] ||
            throw(ArgumentError("solid toroidal checkpoint violates weak nodal charge continuity"))
    end
    iszero(sum(transport)) ||
        throw(ArgumentError("solid toroidal wall collection changed total charge"))
    return nothing
end

function _tse_check_absorption(
    st,
    phase,
    opening,
    angular,
    state,
    report,
    count,
    last_dt,
    contacts,
    transfers,
)
    state isa _TSEAbsorptionState ||
        throw(ArgumentError("solid toroidal checkpoint lacks its absorbing wall state"))
    _tse_validate_absorption_slots(st, state.slots)
    _tse_angular_storage(st, angular, state.slots)
    length(state.seed_provenance) == length(st._weights) && all(
        pair -> length(first(pair).id) == length(first(pair).tag) == length(last(pair)),
        zip(state.seed_provenance, st._weights),
    ) ||
        throw(ArgumentError("solid toroidal absorption seed provenance differs from its inventory"))
    length(state.facets) == length(state.surface_charge) == length(st._walls) ||
        throw(ArgumentError("solid toroidal collected wall shape differs"))
    for (face, row) in enumerate(state.facets)
        _tse_check_absorption_facet(st, face, row)
    end
    _tse_absorption_surface(state.facets) == state.surface_charge || throw(
        ArgumentError("solid toroidal nodal wall charge differs from the collected facet load"),
    )
    captured = sum(row -> BigInt(row.count), state.facets)
    counts_match =
        transfers === nothing ? captured <= contacts :
        captured + _tse_thermal_count(transfers) == contacts
    counts_match ||
        throw(ArgumentError("solid toroidal collected count differs from its wall contact history"))
    _tse_check_absorption_inventory(st, state.slots, state.facets)
    _sce_q_finite(state.initial_angular_momentum) &&
        _tse_angular_momentum(st, angular, state.slots) +
        _tse_absorption_torque(state.facets) +
        _tse_wall_angular_impulse(transfers) == state.initial_angular_momentum || throw(
        ArgumentError("solid toroidal cumulative collector torque does not close axial momentum"),
    )
    if iszero(count)
        state.opening_slots === nothing &&
            state.opening_ell === nothing &&
            all(row -> iszero(row.count), state.facets) ||
            throw(ArgumentError("unadvanced solid toroidal absorption has a wall history"))
        return nothing
    end
    _tse_check_absorption_transition(st, phase, opening, angular, state, report, last_dt)
    (
        count != 1 || all(
            pair -> length(first(pair)) == length(last(pair)),
            zip(state.opening_slots, st._weights),
        )
    ) || throw(
        ArgumentError("solid toroidal first step lacks the original opening marker inventory"),
    )
    return nothing
end

function _tse_reserve_absorption!(st, state)
    for (p, slots) in zip(st.owners, state.slots)
        for a in _tah_particle_arrays(p)
            length(a) < length(slots) && sizehint!(a, length(slots))
        end
    end
    return nothing
end

function _tse_resize_absorption!(st, population, k, state)
    slots = state.slots[k]
    seed = state.seed_provenance[k]
    for a in _tah_particle_arrays(population)
        resize!(a, length(slots))
    end
    for (i, slot) in enumerate(slots)
        population.weight[i] = st._weights[k][slot]
        population.id[i], population.tag[i] = seed.id[slot], seed.tag[slot]
    end
    return nothing
end

function _tse_step_absorbing!(st, old, h, time, count)
    previous = st._absorption::_TSEAbsorptionState
    next, angular, slots, report = _tse_advance_absorbing(
        st,
        old,
        st._ell,
        previous.slots,
        previous.seed_provenance,
        h;
        thermal_step = count,
    )
    work = map(+, st.cumulative_work, _tse_work(report))
    rounding, contacts = _tse_wall_totals(report)
    wall_totals =
        st.cumulative_wall_rounding + rounding, Base.checked_add(st.wall_contacts, contacts)
    facets = map(_tse_add_absorption_facet, previous.facets, report.facets)
    state = _TSEAbsorptionState(
        slots,
        previous.slots,
        st._ell,
        previous.seed_provenance,
        facets,
        previous.surface_charge + report.surface_charge,
        previous.initial_angular_momentum,
    )
    transfers = _tse_cumulative_restitution(st, report)
    _tse_check_wall_history(st, count, report, wall_totals..., transfers)
    _tse_check_absorption(
        st,
        next,
        old,
        angular,
        state,
        report,
        count,
        h,
        last(wall_totals),
        transfers,
    )
    sum(report.base.after) - st.initial_energy ==
    sum(work) + _tse_total_wall_energy(first(wall_totals), transfers, state) ||
        throw(ArgumentError("solid toroidal completed collector work ledger differs"))
    velocity = _tse_prepared_velocities(st, next, angular)
    return _tse_publish!(
        st,
        next,
        angular,
        velocity,
        old,
        time,
        count,
        h,
        st.time,
        st.initial_energy,
        work,
        wall_totals,
        report,
        transfers,
        nothing,
        state,
    )
end

function _tse_absorption_diagnostics(st::ToroidalSolidElectrostaticPIC{T}, phase, state) where {T}
    Q = _exact_rational
    axis, tau = Q(st.mesh.R0), Q(T(2pi))
    facet_area_squared = _CompositeQ[]
    area = T[]
    mean_charge_density = T[]
    for (face, row) in enumerate(state.facets)
        a, b = _tse_wall_edge(st.mesh, face)
        area_squared = (tau * (axis + (a[1] + b[1]) / 2))^2 * sum(abs2, map(-, b, a))
        push!(facet_area_squared, area_squared)
        surface = _sqrt_from_exact(T, area_squared)
        density = _sqrt_from_exact(
            T,
            row.charge^2 / area_squared,
            Int128(0),
            RoundNearest,
            row.charge < 0,
        )
        isfinite(surface) &&
            surface > 0 &&
            isfinite(density) &&
            (iszero(row.charge) || !iszero(density)) || throw(
            ArgumentError("solid toroidal collector area or charge density is unrepresentable"),
        )
        push!(area, surface)
        push!(mean_charge_density, density)
    end
    return (
        facets = st._absorbing_facets,
        live_slots = state.slots,
        cumulative = state.facets,
        surface_charge = state.surface_charge,
        facet_area = area,
        facet_area_squared = facet_area_squared,
        mean_collected_charge_density = mean_charge_density,
        particle_plus_collected_charge = sum(phase.charge) + sum(state.surface_charge),
        initial_angular_momentum = state.initial_angular_momentum,
        axial_angular_impulse = _tse_absorption_torque(state.facets),
        collected_kinetic_energy = _tse_absorption_energy(state.facets),
    )
end
