_ye_reflected_normal(velocity, normal, ::Nothing, face) = (-velocity, -normal)

function _ye_reflected_normal(
    velocity::T,
    normal,
    coefficients::NTuple{2,_YeeLayerQ},
    face,
) where {T}
    e = face == 1 ? coefficients[1] : coefficients[2]
    if isone(e)
        return -velocity, -normal
    end
    ideal = -e * normal
    stored = _from_exact(T, ideal)
    isfinite(stored) && (face == 1 ? _stored_positive(stored) : _stored_positive(-stored)) ||
        throw(ArgumentError("electromagnetic restitution must depart the wall at grid precision"))
    return stored, ideal
end

function _ye_record_reflection!(
    contacts::Vector{_YeeEMSpecularContact},
    contact,
    _mass,
    _incoming,
    _ideal,
    _outgoing,
)
    push!(contacts, contact)
    return nothing
end

function _ye_record_reflection!(
    contacts::Vector{_YeeEMRestitutionContact},
    contact,
    mass,
    incoming,
    ideal,
    outgoing,
)
    # Ideal energy goes to the stationary wall. Rounding is the signed
    # correction to ion kinetic energy, so their difference is the stored
    # kinetic loss in this instantaneous event.
    wall_heat = mass * (incoming^2 - ideal^2) / 2
    velocity_rounding_work = mass * (outgoing^2 - ideal^2) / 2
    wall_heat >= 0 && wall_heat - velocity_rounding_work >= 0 ||
        throw(ArgumentError("electromagnetic restitution must remain passive at grid precision"))
    push!(
        contacts,
        (;
            contact,
            incoming_normal = incoming,
            ideal_outgoing_normal = ideal,
            stored_outgoing_normal = outgoing,
            wall_heat,
            velocity_rounding_work,
        ),
    )
    return nothing
end

# The event changes only the normal drift velocity. Carry the exact contact
# time into both current path integrals.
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
    restitution = _ye_restitution_coefficients(st)
    coefficients = restitution === nothing ? nothing : map(Q, restitution)
    contacts = coefficients === nothing ? _YeeEMSpecularContact[] : _YeeEMRestitutionContact[]
    for (s, (ps, candidate, factor)) in enumerate(zip(species, candidates, factors)),
        p in eachindex(ps.weight)

        u = _ye_first_live_kick(st, fields, ps, p, factor, half)
        x, normal = Q(ps.x[1][p]), Q(u[1])
        linear = x + duration * normal
        elapsed, wall = duration, zero(limit)
        normal_out = u[1]
        departure = normal
        ideal = linear
        if linear <= 0 || linear >= limit
            face = linear <= 0 ? 1 : 2
            wall = face == 1 ? zero(limit) : limit
            elapsed = (wall - x) / normal
            0 < elapsed < duration || throw(
                ArgumentError(
                    "specular electromagnetic drift requires a strict interior contact time",
                ),
            )
            normal_out, departure = _ye_reflected_normal(u[1], normal, coefficients, face)
            ideal = wall + (duration - elapsed) * departure
            0 < ideal < limit ||
                throw(ArgumentError("specular electromagnetic drift reaches a second wall"))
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
            mass = Q(ps.m) * Q(ps.weight[p])
            stored = Q(normal_out)
            contact = (;
                population = s,
                slot = p,
                id = ps.id[p],
                tag = ps.tag[p],
                side = iszero(wall) ? :left : :right,
                elapsed,
                wall_momentum = mass * (normal - stored),
                position_rounding = y - ideal,
            )
            _ye_record_reflection!(contacts, contact, mass, normal, departure, stored)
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

function _ye_specular_snapshot(
    ::_YeeEMReflectingWall{C,R},
    time::T,
    fields,
    species,
    contacts::Union{Vector{_YeeEMSpecularContact},Vector{_YeeEMRestitutionContact}},
) where {C,R,T}
    opening = YeeFields{1,T}(map(copy, fields.E), map(copy, fields.B))
    positions = Vector{T}[collect(ps.x[1]) for ps in species]
    velocities = NTuple{3,Vector{T}}[map(collect, ps.v) for ps in species]
    receipt = if contacts isa Vector{_YeeEMSpecularContact}
        _YeeEMSpecularReceipt{T}(time, opening, positions, velocities, contacts)
    else
        _YeeEMRestitutionReceipt{T}(time, opening, positions, velocities, contacts)
    end
    receipt isa R ||
        throw(ArgumentError("Yee electromagnetic wall contact receipt differs from its policy"))
    return receipt
end

function _ye_specular_wall_status(receipt::_YeeEMSpecularReceipt)
    z = zero(_YeeLayerQ)
    momentum = ntuple(2) do i
        side = i == 1 ? :left : :right
        sum((c.wall_momentum for c in receipt.contacts if c.side === side); init = z)
    end
    return (contacts = copy(receipt.contacts), wall_momentum = momentum, wall_work = (z, z))
end

function _ye_specular_wall_status(receipt::_YeeEMRestitutionReceipt)
    z = zero(_YeeLayerQ)
    momentum = heat = rounding = (z, z)
    for entry in receipt.contacts
        contact = entry.contact
        side = contact.side === :left ? 1 : 2
        momentum = Base.setindex(momentum, momentum[side] + contact.wall_momentum, side)
        heat = Base.setindex(heat, heat[side] + entry.wall_heat, side)
        rounding = Base.setindex(rounding, rounding[side] + entry.velocity_rounding_work, side)
    end
    return (
        contacts = copy(receipt.contacts),
        wall_momentum = momentum,
        wall_work = (z, z),
        wall_heat = heat,
        velocity_rounding_work = rounding,
        wall_energy_transfer = map(-, heat, rounding),
    )
end
