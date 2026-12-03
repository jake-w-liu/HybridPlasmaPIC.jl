# The specular event changes only the sign of the represented normal drift
# velocity. Carry the exact contact time into both current path integrals.
function _ye_specular_drift!(
    out,
    workspace,
    st::YeeElectromagneticPIC{T},
    species,
    candidates,
    fields,
    factors,
    duration,
) where {T}
    Q = _exact_rational
    n = st.g.n[1]
    limit, delta = Q(st.g.L[1]), Q(st.g.dx[1])
    width, half = Q(st.shape.half_width), duration / 2
    h, twoa2, denom = limit / n, 2 * width^2, 24 * width^2
    transverse = ntuple(_ -> zeros(_YeeLayerQ, n + 1), 2)
    contacts = _YeeEMSpecularContact[]
    for (s, (ps, candidate, factor)) in enumerate(zip(species, candidates, factors)),
        p in eachindex(ps.weight)

        u = _ye_first_live_kick(st, fields, ps, p, factor, half)
        x, normal = Q(ps.x[1][p]), Q(u[1])
        linear = x + duration * normal
        elapsed, wall = duration, zero(limit)
        normal_out = u[1]
        ideal = linear
        if linear <= 0 || linear >= limit
            wall = linear <= 0 ? zero(limit) : limit
            elapsed = (wall - x) / normal
            0 < elapsed < duration || throw(
                ArgumentError(
                    "specular electromagnetic drift requires a strict interior contact time",
                ),
            )
            ideal = wall - (duration - elapsed) * normal
            0 < ideal < limit ||
                throw(ArgumentError("specular electromagnetic drift reaches a second wall"))
            normal_out = -u[1]
        end

        endpoint = _ye_drift_endpoint(T, ideal, limit)
        candidate.x[1][p] = endpoint
        candidate.v[1][p] = normal_out
        candidate.v[2][p] = u[2]
        candidate.v[3][p] = u[3]

        charge_per_length = Q(ps.q) * Q(ps.weight[p]) / delta
        y = Q(endpoint)
        transverse_per_time = ntuple(c -> charge_per_length * Q(u[c+1]), 2)
        if elapsed == duration
            segment = map(f -> duration * f, transverse_per_time)
            _yee_add_transverse_segment!(transverse, x, y, segment, h, width, twoa2, denom, n)
        else
            incoming = map(f -> elapsed * f, transverse_per_time)
            outgoing = map(f -> (duration - elapsed) * f, transverse_per_time)
            _yee_add_transverse_segment!(transverse, x, wall, incoming, h, width, twoa2, denom, n)
            _yee_add_transverse_segment!(transverse, wall, y, outgoing, h, width, twoa2, denom, n)
            # The wall receives the opposite of the particle's momentum change.
            # Changing the sign of the normal component preserves its square
            # exactly in storage, so there is no kinetic-energy rounding here.
            mass = Q(ps.m) * Q(ps.weight[p])
            push!(
                contacts,
                (;
                    population = s,
                    slot = p,
                    id = ps.id[p],
                    tag = ps.tag[p],
                    side = iszero(wall) ? :left : :right,
                    elapsed,
                    wall_momentum = mass * (normal - Q(normal_out)),
                    position_rounding = y - ideal,
                ),
            )
        end
    end

    # The two exact cumulative cloud differences share the wall value, so it
    # cancels in the longitudinal sum before any current entry is rounded.
    start = [ps.x[1] for ps in species]
    finish = [ps.x[1] for ps in candidates]
    yee_longitudinal_impulse!(out[1], species, start, finish, st.g, workspace; shape = st.shape)
    _yee_store_transverse_impulse!(out, transverse, T)
    return contacts
end

function _ye_specular_snapshot(::Type{T}, time, fields, species, contacts) where {T}
    return _YeeEMSpecularReceipt{T}(
        time,
        YeeFields{1,T}(map(copy, fields.E), map(copy, fields.B)),
        Vector{T}[collect(ps.x[1]) for ps in species],
        NTuple{3,Vector{T}}[map(collect, ps.v) for ps in species],
        contacts,
    )
end

function _ye_specular_wall_status(receipt::_YeeEMSpecularReceipt)
    z = zero(_YeeLayerQ)
    momentum = ntuple(2) do i
        side = i == 1 ? :left : :right
        sum((c.wall_momentum for c in receipt.contacts if c.side === side); init = z)
    end
    return (contacts = copy(receipt.contacts), wall_momentum = momentum, wall_work = (z, z))
end
