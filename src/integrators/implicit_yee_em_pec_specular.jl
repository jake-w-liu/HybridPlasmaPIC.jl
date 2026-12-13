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
        phase isa _PyeePECReflectionInterval &&
            throw(ArgumentError("compatible Yee wall history requires its specular policy"))
    else
        _pyee_pec(st.g) &&
            st.orbit_schedule === nothing &&
            work.max_contacts > 0 &&
            length(work.paths) == count &&
            length(work.lorentz_impulse) == 3 &&
            (phase === nothing || phase isa _PyeePECReflectionInterval) ||
            throw(ArgumentError("compatible PEC reflection storage differs from its wall policy"))
    end
    return nothing
end

_pyee_specular_parity(path) = isodd(path.count) ? -1 : 1
_pyee_specular_side(first, ordinal) = isodd(ordinal) ? first : 3 - first
_pyee_specular_outward(side) = side == 1 ? -1 : 1

function _pyee_specular_momentum_matches(change, wall, lorentz, residual)
    return (change[1] + sum(wall), change[2], change[3]) == map(+, lorentz, residual)
end

function _pyee_specular_path(x, displacement, L, budget)
    travel = abs(displacement)
    left = displacement < 0
    first_distance = left ? x : L - x
    first_side = left ? 1 : 2
    if iszero(travel) || travel < first_distance
        return _PyeePECReflectionPath(x + displacement, travel, first_distance, 0, first_side)
    end
    # Count before converting or visiting any reflected leg. An exact
    # opening or closing contact belongs to this interval.
    full = floor(BigInt, (travel - first_distance) / L)
    full < budget || throw(_CompatibleYeeTrialError(:pec_wall_contact_budget))
    count = Int(full) + 1
    distance = travel - first_distance - full * L
    last_side = _pyee_specular_side(first_side, count)
    finish = last_side == 1 ? distance : L - distance
    return _PyeePECReflectionPath(finish, travel, first_distance, count, first_side)
end

@inline function _pyee_specular_edge(x, y, lower, dx, width)
    if x == y
        return last(_yee_cloud_edge(x, lower, dx, width))
    end
    return (
        first(_yee_cloud_edge(y, lower, dx, width)) - first(_yee_cloud_edge(x, lower, dx, width))
    ) / (y - x)
end

function _pyee_specular_leg!(w, geometry, marker, x, y, fraction, parity, velocity, charge, qm)
    z = zero(_PyeeRational)
    iszero(fraction) && return (z, z, z)
    dx, width, n = geometry.dx, geometry.width, geometry.cells
    ex = ey = ez = by = bz = z
    current = fraction * charge
    vx, vy, vz = velocity
    for edge in _yee_cloud_edge_span(x, y, dx, width, n)
        weight = _pyee_specular_edge(x, y, edge * dx, dx, width)
        i = edge + 1
        w.exact_current[1][i] += current * (parity * vx) * weight
        ex += dx * weight * w.mean_E[1][i]
        by += dx * weight * w.mean_B[2][i]
        bz += dx * weight * w.mean_B[3][i]
    end
    for node in _yee_cloud_node_span(x, y, dx, width, n)
        weight = _yee_cloud_node_path(x, y, node, dx, width)
        i = node + 1
        w.exact_current[2][i] += current * vy * weight / dx
        w.exact_current[3][i] += current * vz * weight / dx
        ey += weight * w.mean_E[2][i]
        ez += weight * w.mean_E[3][i]
    end
    # Polar E and axial B are reflected into the unfolded coordinate.
    # With homogeneous 1D PEC, the normal B component is exactly zero.
    electric = (parity * ex, ey, ez)
    magnetic = (z, parity * by, parity * bz)
    for c = 1:3
        w.Ep[c][marker] += fraction * electric[c]
        w.Bp[c][marker] += fraction * magnetic[c]
    end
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

function _pyee_couple_specular!(w, g::YeeGrid{1}, shape)
    specular = w.specular::_PyeePECSpecularWork
    Q = _exact_rational
    geometry = (dx = Q(g.dx[1]), width = Q(shape.half_width), cells = g.n[1], length = Q(g.L[1]))
    z = zero(_PyeeRational)
    empty!(specular.contacts)
    specular.ledger = nothing
    foreach(
        a -> fill!(a, z),
        (w.exact_current..., w.Ep..., w.Bp..., w.kinematic_bound, specular.lorentz_impulse),
    )
    marker = 0
    for (population, ps) in enumerate(w.old_species)
        qm = w.factors[population]
        for p in eachindex(ps.weight)
            marker += 1
            path = specular.paths[marker]
            mass = Q(ps.m) * Q(ps.weight[p])
            charge = Q(ps.q) * Q(ps.weight[p])
            slot = marker
            velocity = ntuple(c -> w.average_velocity[c][slot], 3)
            virtual = iszero(path.count) ? (z, z, z) : _pyee_proper_velocity(ps, p)
            x = Q(ps.x[1][p])
            previous = z
            parity = 1
            for ordinal = 1:path.count
                fraction = (path.first_distance + (ordinal - 1) * geometry.length) / path.travel
                side = _pyee_specular_side(path.first_side, ordinal)
                plate = side == 1 ? z : geometry.length
                kick = _pyee_specular_leg!(
                    w,
                    geometry,
                    marker,
                    x,
                    plate,
                    fraction - previous,
                    parity,
                    velocity,
                    charge,
                    qm,
                )
                _pyee_specular_lorentz!(specular, kick, parity, mass)
                virtual = map(+, virtual, kick)
                incoming = (parity * virtual[1], virtual[2], virtual[3])
                impulse = 2mass * incoming[1]
                push!(
                    specular.contacts,
                    _PyeePECSpecularContact((
                        population,
                        p,
                        ps.id[p],
                        ps.tag[p],
                        ordinal,
                        side,
                        fraction,
                        incoming,
                        impulse,
                    )),
                )
                parity = -parity
                x, previous = plate, fraction
            end
            stored = w.lift[1][marker]
            finish = iszero(path.count) ? stored : path.finish
            kick = _pyee_specular_leg!(
                w,
                geometry,
                marker,
                x,
                finish,
                1 - previous,
                parity,
                velocity,
                charge,
                qm,
            )
            _pyee_specular_lorentz!(specular, kick, parity, mass)
            # The zero-contact reduction keeps the existing represented
            # straight gather. Reflected legs keep exact event timing, so
            # their rounding defect comes solely from the last deposit.
            first = iszero(path.count) ? x : path.finish
            _pyee_specular_rounding!(
                w,
                geometry,
                first,
                stored,
                abs(charge * (stored - path.finish)),
            )
        end
    end
    return nothing
end

function _pyee_specular_lorentz!(specular, kick, parity, mass)
    specular.lorentz_impulse[1] += mass * parity * kick[1]
    specular.lorentz_impulse[2] += mass * kick[2]
    specular.lorentz_impulse[3] += mass * kick[3]
    return nothing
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
    all(i -> isassigned(contacts, i), eachindex(contacts)) ||
        throw(ArgumentError("compatible PEC reflection contact list has unassigned rows"))
    for event in contacts
        key = (event.population, event.slot)
        1 <= event.population <= length(species) ||
            throw(ArgumentError("compatible PEC reflection population is outside its phase"))
        ps = species[event.population]
        ordered =
            key == previous ?
            event.ordinal == ordinal + 1 &&
            previous_fraction < event.fraction &&
            event.side != side : isless(previous, key) && event.ordinal == 1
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
    work = w.specular
    work === nothing && return nothing
    counts, impulse = _pyee_specular_contact_totals(
        st,
        work.contacts,
        w.old_species,
        _CompatibleYeeTrialError(:pec_incident_momentum),
    )
    residual = ntuple(_ -> zero(_PyeeRational), 3)
    L = Q(st.g.L[1])
    marker = 0
    for (opening, closing) in zip(w.old_species, w.endpoint_species), p in eachindex(opening.weight)
        marker += 1
        path = work.paths[marker]
        x, v = Q(opening.x[1][p]), Q(opening.v[1][p])
        outward = (iszero(x) && v < 0) || (x == L && v > 0)
        outward &&
            (iszero(path.count) || !iszero(path.first_distance)) &&
            throw(_CompatibleYeeTrialError(:pec_opening_contact))
        terminal = path.count > 0 && path.travel == path.first_distance + (path.count - 1) * L
        if terminal
            side = _pyee_specular_side(path.first_side, path.count)
            _pyee_specular_outward(side) * Q(closing.v[1][p]) < 0 ||
                throw(_CompatibleYeeTrialError(:pec_terminal_release))
        end
        mass = Q(opening.m) * Q(opening.weight[p])
        residual = (
            residual[1] + mass * _pyee_specular_parity(path) * w.force_residual[1][marker],
            residual[2] + mass * w.force_residual[2][marker],
            residual[3] + mass * w.force_residual[3][marker],
        )
    end
    lorentz = Tuple(work.lorentz_impulse)
    _pyee_specular_momentum_matches(momentum_change, impulse, lorentz, residual) ||
        throw(ArgumentError("compatible PEC specular momentum balance does not close"))
    work.ledger = _PyeePECSpecularLedger((work.contacts, counts, impulse, lorentz, residual))
    return nothing
end
