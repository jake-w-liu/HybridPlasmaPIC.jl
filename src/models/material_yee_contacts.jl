# An electron or ion reaching a collecting edge is transferred once, even
# if two or three collector faces are reached at exactly the same time.
function _my_collectors(cfg, ps, v, sides)
    Q = _exact_rational
    return ntuple(length(sides)) do d
        side = sides[d]
        iszero(side) && return Int8(0)
        law = cfg.collectors[d][_aep_face_index(side)]
        law === :capture && return side
        law === nothing && return Int8(0)
        return _ye_sheath_transmits(Q(ps.m), v[d], Q(ps.q) * law) ? side : Int8(0)
    end
end

function _my_event!(events, cfg, step, t, population, ps, i, kind, point, sides, v0, v1)
    Q = _exact_rational
    weight = Q(ps.weight[i])
    amount = Q(ps.q) * weight
    charge = kind === :birth ? -amount : kind === :capture ? amount : zero(amount)
    p0, e0 = _my_kinetics(cfg, ps, weight, v0)
    p1, e1 = _my_kinetics(cfg, ps, weight, v1)
    push!(
        events,
        (;
            step,
            elapsed = t,
            population,
            id = ps.id[i],
            tag = ps.tag[i],
            kind,
            point,
            sides,
            incoming = v0,
            outgoing = v1,
            charge,
            momentum = map(-, p0, p1),
            energy = e0 - e1,
        ),
    )
    return nothing
end

function _my_totals(totals, events)
    result = totals
    for e in events
        n = count(!iszero, e.sides)
        for d in eachindex(e.sides)
            iszero(e.sides[d]) && continue
            f = _aep_face_index(e.sides[d])
            prior = result[d][f]
            update = (
                charge = prior.charge + e.charge / n,
                momentum = map((a, b) -> a + b / n, prior.momentum, e.momentum),
                energy = prior.energy + e.energy / n,
            )
            result = Base.setindex(result, Base.setindex(result[d], update, f), d)
        end
    end
    return result
end

function _my_rel_return(cfg, ps, i, step, pop, ordinal, sides, touching, incoming)
    Q = _exact_rational
    T = typeof(cfg.c)
    faces = ntuple(d -> _aep_mixed_face(cfg.wall_laws, d, sides[d]), 3)
    diffuse = findfirst(f -> f isa _AdaptiveYeeThermalFace, faces)
    if diffuse !== nothing
        # The lowest-index incident thermal face supplies the flux bath.
        # Condition its hemisphere on the remaining inward half spaces.
        axis = diffuse
        f = _aep_face_index(sides[axis])
        temp = faces[axis].temperature[axis]
        law = (temperature = temp,)
        key = _combine_seed(cfg.wall_seed, UInt64(ordinal))
        mixed = (laws = (law, law), seed = _combine_seed(key, UInt64(axis)))
        marker = (population = pop, slot = 0, id = ps.id[i])
        v, _ = _ye_relativistic_thermal_departure(
            T,
            mixed,
            marker,
            step,
            f,
            incoming[axis],
            (),
            cfg.c,
            Q(ps.m),
        )
        return ntuple(Val(3)) do d
            u = v[mod1(d - axis + 1, 3)]
            iszero(touching[d]) ? u : -touching[d] * abs(u)
        end
    end

    # Attenuate each incident proper normal independently, then use one
    # common Lorentz conversion. This is order independent at corners.
    contracted = ntuple(Val(3)) do d
        _aep_mixed_passive_velocity(faces[d], sides[d], incoming[d])
    end
    speed2 = sum(abs2, incoming)
    scale2 = Q(cfg.c)^2 / (Q(cfg.c)^2 - speed2 + sum(abs2, contracted))
    stored(mode) =
        map(contracted) do v
            _sqrt_from_exact(T, v^2 * scale2, Int128(0), mode, v < 0)
        end
    out = stored(RoundNearest)
    if sum(u -> Q(u)^2, out) > speed2
        out = stored(RoundToZero)
    end
    return out
end

function _my_return(cfg, ps, i, step, pop, ordinal, sides, touching, incoming)
    T = typeof(cfg.c)
    extended = ntuple(d -> d <= length(sides) ? sides[d] : Int8(0), 3)
    v = if cfg.relativistic
        _my_rel_return(cfg, ps, i, step, pop, ordinal, extended, touching, incoming)
    else
        # Unique IDs supply the stable draw key across compaction and migration.
        exact = _yee_mixed_departure(T, cfg, ps, i, step, pop, ordinal, extended, touching, incoming, 0)
        map(u -> _from_exact(T, u), exact)
    end
    all(d -> touching[d] * v[d] <= 0, 1:3) ||
        throw(ArgumentError("material Yee departure points outside a touching face"))
    return _my_velocity(v, cfg.c, cfg.relativistic)
end

function _my_flight!(cfg, step, pop, ps, i, factors, fields, current, surface, events)
    Q = _exact_rational
    T = typeof(cfg.c)
    D = length(cfg.dx)
    z = zero(_CompositeQ)
    point = map(a -> Q(a[i]), ps.x)
    v = _my_kick(cfg, factors, fields, map(a -> a[i], ps.x), map(a -> a[i], ps.v))
    charge = Q(ps.q) * Q(ps.weight[i])
    lengths = ntuple(d -> d <= D ? cfg.lengths[d] : one(z), 3)
    # The motion is exact. Its charge follows places of 128 bits.
    elapsed, place = z, point
    contacts, budget = 0, cfg.max_segments
    while elapsed < Q(cfg.dt)
        incoming = map(Q, v)
        start = point
        extended = ntuple(d -> d <= D ? start[d] : z, 3)
        duration, tied =
            _aep_next_contact(extended, incoming, lengths, cfg.periodic, Q(cfg.dt) - elapsed)
        sides = ntuple(d -> tied[d], D)
        contact = ntuple(d -> start[d] + duration * incoming[d], D)
        hit = any(!iszero, sides)
        ends = !hit || duration == Q(cfg.dt) - elapsed
        endpoint = if ends
            # Materialize once, only at the end of the entire flight. A
            # rounded interior position must never manufacture a new impact.
            ntuple(D) do d
                a = contact[d]
                x = Q(_from_exact(T, a))
                0 < a < lengths[d] &&
                    !(0 < x < lengths[d]) &&
                    throw(ArgumentError("material Yee endpoint rounds onto a plate"))
                x
            end
        else
            contact
        end
        next = ends ? endpoint : map(_my_short, endpoint)
        budget = _my_leg!(current, cfg, place, next, duration, v, charge, budget)
        elapsed += duration
        # Events describe the exact hit even at the end of the fine step.
        # Only the grid path and a surviving marker use the stored endpoint.
        point, place = contact, next
        hit || break
        contacts < cfg.max_contacts || throw(ArgumentError("material Yee contact budget exhausted"))
        contacts += 1
        receivers = _my_collectors(cfg, ps, incoming, sides)
        if any(!iszero, receivers)
            _my_deposit!(surface, cfg, place, charge)
            _my_event!(
                events,
                cfg,
                step,
                elapsed,
                pop,
                ps,
                i,
                :capture,
                point,
                receivers,
                incoming,
                (z, z, z),
            )
            return false
        end
        padded = ntuple(d -> d <= D ? contact[d] : z, 3)
        touching = _aep_touching_pec_faces(padded, lengths, cfg.periodic)
        v = _my_return(cfg, ps, i, step, pop, contacts, sides, touching, incoming)
        _my_event!(
            events,
            cfg,
            step,
            elapsed,
            pop,
            ps,
            i,
            :return,
            point,
            sides,
            incoming,
            map(Q, v),
        )
    end
    for d in eachindex(point)
        ps.x[d][i] = _from_exact(T, place[d])
    end
    for c = 1:3
        ps.v[c][i] = v[c]
    end
    return true
end

function _my_inject!(cfg, species, events, surface, step, issued, owner = nothing)
    Q = _exact_rational
    z = zero(_CompositeQ)
    while issued < length(cfg.births)
        b = cfg.births[issued+1]
        b.step > step && break
        b.step == step || throw(ArgumentError("material Yee emission schedule skipped an event"))
        issued += 1
        owner === nothing || owner(b.position) || continue
        ps = species[b.population]
        foreach(push!, ps.x, b.position)
        foreach(push!, ps.v, b.velocity)
        push!(ps.weight, b.weight)
        push!(ps.id, b.id)
        push!(ps.tag, b.tag)
        point = map(Q, b.position)
        sides = ntuple(d -> d == b.axis ? b.side : Int8(0), length(point))
        _my_deposit!(surface, cfg, point, -Q(ps.q) * Q(b.weight))
        _my_event!(
            events,
            cfg,
            step,
            z,
            b.population,
            ps,
            length(ps.weight),
            :birth,
            point,
            sides,
            (z, z, z),
            map(Q, b.velocity),
        )
    end
    return issued
end
