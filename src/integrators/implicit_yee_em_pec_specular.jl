_pyee_wall_budget(::Nothing) = nothing
_pyee_wall_budget(work::_PyeePECSpecularWork) = work.max_contacts

_pyee_make_specular_work(::Nothing, count) = nothing
_pyee_make_specular_work(budget::Int, count) = _PyeePECSpecularWork(
    budget,
    Vector{_PyeePECReflectionPath}(undef, count),
    _PyeePECSpecularContact[],
    zeros(_PyeeRational, 3),
    nothing,
)

_pyee_specular_arrays(::Nothing) = ()
_pyee_specular_arrays(w::_PyeePECSpecularWork) = (w.paths, w.contacts, w.lorentz_impulse)

function _pyee_specular_storage(st, count)
    work = st.work.specular
    phase = st.orbit_phase
    if work === nothing
        phase isa Union{_PyeePECReflectionInterval,_PyeeReflectedOrbitPhase} &&
            throw(ArgumentError("compatible Yee wall history requires its specular policy"))
    else
        history =
            st.orbit_schedule === nothing ?
            phase === nothing || phase isa _PyeePECReflectionInterval :
            phase isa _PyeeReflectedOrbitPhase
        _pyee_pec(st.g) &&
            work.max_contacts > 0 &&
            length(work.paths) == count &&
            length(work.lorentz_impulse) == 3 &&
            history ||
            throw(ArgumentError("compatible PEC reflection storage differs from its wall policy"))
    end
    return nothing
end

_pyee_specular_parity(path) = isodd(path.previous + path.count) ? -1 : 1
_pyee_specular_side(first, ordinal) = isodd(ordinal) ? first : 3 - first
_pyee_specular_outward(side) = side == 1 ? -1 : 1

function _pyee_specular_momentum_matches(change, wall, lorentz, residual)
    return (change[1] + sum(wall), change[2], change[3]) == map(+, lorentz, residual)
end

function _pyee_specular_path(x, displacement, L, budget, previous = 0)
    travel = abs(displacement)
    left = displacement < 0
    first_distance = left ? x : L - x
    first_side = left ? 1 : 2
    if iszero(travel) || travel < first_distance
        return _PyeePECReflectionPath(
            x + displacement,
            travel,
            first_distance,
            previous,
            0,
            first_side,
        )
    end
    # Count before converting or visiting any reflected leg. An exact
    # opening or closing contact belongs to this interval.
    full = floor(BigInt, (travel - first_distance) / L)
    full < budget - previous || throw(_CompatibleYeeTrialError(:pec_wall_contact_budget))
    count = Int(full) + 1
    distance = travel - first_distance - full * L
    last_side = _pyee_specular_side(first_side, count)
    finish = last_side == 1 ? distance : L - distance
    return _PyeePECReflectionPath(finish, travel, first_distance, previous, count, first_side)
end

@inline function _pyee_specular_edge(x, y, lower, dx, width)
    if x == y
        return last(_yee_cloud_edge(x, lower, dx, width))
    end
    return (
        first(_yee_cloud_edge(y, lower, dx, width)) - first(_yee_cloud_edge(x, lower, dx, width))
    ) / (y - x)
end

# `fraction` is the share of the whole interval spent on this straight piece and
# `legs` the number of equal subcycles. The return value is its chart velocity kick.
function _pyee_specular_leg!(
    w,
    geometry,
    slot,
    x,
    y,
    fraction,
    legs,
    parity,
    velocity,
    charge,
    qm,
)
    z = zero(_PyeeRational)
    iszero(fraction) && return (z, z, z)
    electric, magnetic = _pyee_cavity_leg!(
        w,
        geometry,
        slot,
        x,
        y,
        fraction * charge,
        fraction * legs,
        parity,
        velocity,
    )
    _, kick = _euler_kick_parts(
        velocity...,
        electric...,
        magnetic...,
        w.tau * fraction * qm,
        Val(:predict),
    )
    return (kick[4], kick[5], kick[6])
end

function _pyee_specular_rounding!(w, geometry, x, y, defect)
    iszero(defect) && return nothing
    dx, width, n = geometry.dx, geometry.width, geometry.cells
    for edge in _yee_cloud_edge_span(x, y, dx, width, n)
        bound = defect * _pyee_specular_edge(x, y, edge * dx, dx, width)
        w.kinematic_bound[edge+1] += bound
        w.kinematic_bound[edge+2] += bound
    end
    return nothing
end

function _pyee_couple_specular!(w, g::YeeGrid{1}, shape, solution, counts)
    specular = w.specular::_PyeePECSpecularWork
    z = zero(_PyeeRational)
    geometry = _pyee_cavity_geometry(g, shape)
    empty!(specular.contacts)
    specular.ledger = nothing
    foreach(
        a -> fill!(a, z),
        (w.exact_current..., w.Ep..., w.Bp..., w.kinematic_bound, specular.lorentz_impulse),
    )
    slot_base = 0
    for (population, ps) in enumerate(w.old_species)
        n = nparticles(ps)
        legs = counts === nothing ? 1 : counts[population]
        # Contacts are listed by marker and then by time.
        for p in eachindex(ps.weight), leg = 1:legs
            block = slot_base + (leg - 1) * n
            _pyee_couple_specular_leg!(w, geometry, solution, population, p, block, leg, legs)
        end
        slot_base += legs * n
    end
    return nothing
end

function _pyee_couple_specular_leg!(w, geometry, solution, population, p, block, leg, legs)
    specular, orbits = w.specular::_PyeePECSpecularWork, w.orbits
    Q, z = _exact_rational, zero(_PyeeRational)
    ps, qm = w.old_species[population], w.factors[population]
    n = nparticles(ps)
    slot = block + p
    path = specular.paths[slot]
    mass = Q(ps.m) * Q(ps.weight[p])
    charge = Q(ps.q) * Q(ps.weight[p])
    velocity = ntuple(c -> w.average_velocity[c][slot], 3)
    virtual = if iszero(path.count)
        (z, z, z)
    elseif leg == 1
        _pyee_proper_velocity(ps, p)
    else
        ntuple(c -> Q(solution[3*(block-n)+(c-1)*n+p]), 3)
    end
    x = orbits === nothing ? Q(ps.x[1][p]) : (orbits::_PyeeOrbitWork).origins[slot]
    previous = (leg - 1) * one(_PyeeRational) / legs
    parity = isodd(path.previous) ? -1 : 1
    for contact = 1:path.count
        share = (path.first_distance + (contact - 1) * geometry.length) / path.travel
        fraction = (leg - 1 + share) / legs
        side = _pyee_specular_side(path.first_side, contact)
        plate = side == 1 ? z : geometry.length
        kick = _pyee_specular_leg!(
            w,
            geometry,
            slot,
            x,
            plate,
            fraction - previous,
            legs,
            parity,
            velocity,
            charge,
            qm,
        )
        _pyee_specular_lorentz!(specular, kick, parity, mass)
        virtual = map(+, virtual, kick)
        incoming = (parity * virtual[1], virtual[2], virtual[3])
        push!(
            specular.contacts,
            _PyeePECSpecularContact((
                population,
                p,
                ps.id[p],
                ps.tag[p],
                path.previous + contact,
                side,
                fraction,
                incoming,
                2mass * incoming[1],
            )),
        )
        parity = -parity
        x, previous = plate, fraction
    end
    stored = w.lift[1][slot]
    finish = iszero(path.count) ? stored : path.finish
    kick = _pyee_specular_leg!(
        w,
        geometry,
        slot,
        x,
        finish,
        leg * one(_PyeeRational) / legs - previous,
        legs,
        parity,
        velocity,
        charge,
        qm,
    )
    _pyee_specular_lorentz!(specular, kick, parity, mass)
    # The zero-contact reduction keeps the existing represented straight gather.
    # Reflected legs keep exact event timing, so their rounding defect comes solely
    # from the last deposit. Subcycles store the exact finish and have no defect.
    first = iszero(path.count) ? x : path.finish
    _pyee_specular_rounding!(w, geometry, first, stored, abs(charge * (stored - path.finish)))
    return nothing
end

function _pyee_specular_lorentz!(specular, kick, parity, mass)
    specular.lorentz_impulse[1] += mass * parity * kick[1]
    specular.lorentz_impulse[2] += mass * kick[2]
    specular.lorentz_impulse[3] += mass * kick[3]
    return nothing
end

# One leg meets the two plates alternately. A later leg may return to the same plate.
function _pyee_specular_new_leg(previous, fraction, legs)
    return max(1, ceil(BigInt, previous * legs)) <= min(legs - 1, floor(BigInt, fraction * legs))
end

function _pyee_specular_contact_totals(
    st,
    contacts,
    species,
    incidence_error = ArgumentError("compatible PEC reflection lacks outward incidence"),
)
    Q = _exact_rational
    count = (0, 0)
    impulses = ntuple(_ -> zero(_PyeeRational), 2)
    previous = (0, 0)
    previous_fraction = zero(_PyeeRational)
    ordinal = side = 0
    schedule = st.orbit_schedule
    all(i -> isassigned(contacts, i), eachindex(contacts)) ||
        throw(ArgumentError("compatible PEC reflection contact list has unassigned rows"))
    for event in contacts
        key = (event.population, event.slot)
        1 <= event.population <= length(species) ||
            throw(ArgumentError("compatible PEC reflection population is outside its phase"))
        ps = species[event.population]
        legs = schedule === nothing ? 1 : schedule[event.population]
        ordered = if key == previous
            event.ordinal == ordinal + 1 &&
                previous_fraction < event.fraction &&
                (
                    event.side != side ||
                    _pyee_specular_new_leg(previous_fraction, event.fraction, legs)
                )
        else
            isless(previous, key) && event.ordinal == 1
        end
        1 <= event.slot <= nparticles(ps) &&
            ps.id[event.slot] == event.id &&
            ps.tag[event.slot] == event.tag &&
            1 <= event.side <= 2 &&
            1 <= event.ordinal <= st.work.specular.max_contacts &&
            ordered &&
            all(isfinite, (event.fraction, event.incoming..., event.impulse)) &&
            0 <= event.fraction <= 1 &&
            event.impulse == 2 * Q(ps.m) * Q(ps.weight[event.slot]) * event.incoming[1] ||
            throw(ArgumentError("compatible PEC reflection contact or identity is inconsistent"))
        _pyee_specular_outward(event.side) * event.incoming[1] > 0 || throw(incidence_error)
        count = Base.setindex(count, Base.checked_add(count[event.side], 1), event.side)
        impulses = Base.setindex(impulses, impulses[event.side] + event.impulse, event.side)
        previous, previous_fraction, ordinal, side = key, event.fraction, event.ordinal, event.side
    end
    return count, impulses
end

function _pyee_finish_specular!(st::ImplicitYeeEMPICStepper, momentum_change)
    w, Q = st.work, _exact_rational
    work, orbits, schedule = w.specular, w.orbits, st.orbit_schedule
    work === nothing && return nothing
    residual = ntuple(_ -> zero(_PyeeRational), 3)
    L = Q(st.g.L[1])
    slot_base = 0
    for (population, ps) in enumerate(w.old_species)
        n = nparticles(ps)
        legs = schedule === nothing ? 1 : schedule[population]
        for p in eachindex(ps.weight)
            mass = Q(ps.m) * Q(ps.weight[p])
            chart = Q(ps.v[1][p])
            for leg = 1:legs
                block = slot_base + (leg - 1) * n
                slot = block + p
                path = work.paths[slot]
                x = orbits === nothing ? Q(ps.x[1][p]) : (orbits::_PyeeOrbitWork).origins[slot]
                opening = isodd(path.previous) ? -chart : chart
                chart = Q(w.z[3*block+p])
                parity = _pyee_specular_parity(path)
                _pyee_check_specular_leg(path, x, opening, parity * chart, L)
                residual = (
                    residual[1] + mass * parity * w.force_residual[1][slot],
                    residual[2] + mass * w.force_residual[2][slot],
                    residual[3] + mass * w.force_residual[3][slot],
                )
            end
        end
        slot_base += legs * n
    end
    counts, impulse = _pyee_specular_contact_totals(
        st,
        work.contacts,
        w.old_species,
        _CompatibleYeeTrialError(:pec_incident_momentum),
    )
    lorentz = Tuple(work.lorentz_impulse)
    _pyee_specular_momentum_matches(momentum_change, impulse, lorentz, residual) ||
        throw(ArgumentError("compatible PEC specular momentum balance does not close"))
    work.ledger = _PyeePECSpecularLedger((work.contacts, counts, impulse, lorentz, residual))
    return nothing
end

# A leg that opens on a plate reflects there exactly when its normal momentum points
# outward, and one that closes on a plate must leave it moving inward.
function _pyee_check_specular_leg(path, x, opening, closing, L)
    immediate = path.count > 0 && iszero(path.first_distance)
    outward = (iszero(x) && opening < 0) || (x == L && opening > 0)
    outward && !immediate && throw(_CompatibleYeeTrialError(:pec_opening_contact))
    immediate && !outward && throw(_CompatibleYeeTrialError(:pec_incident_momentum))
    if path.count > 0 && path.travel == path.first_distance + (path.count - 1) * L
        side = _pyee_specular_side(path.first_side, path.count)
        _pyee_specular_outward(side) * closing < 0 ||
            throw(_CompatibleYeeTrialError(:pec_terminal_release))
    end
    return nothing
end
