_ye_reflected_normal(normal, ::Nothing, face) = -normal
_ye_reflected_normal(normal, coefficients::NTuple{2,_YeeLayerQ}, face) =
    -coefficients[face] * normal

function _ye_store_reflected_normal(::Type{T}, normal, face) where {T}
    stored = _from_exact(T, normal)
    isfinite(stored) && (face == 1 ? _stored_positive(stored) : _stored_positive(-stored)) ||
        throw(ArgumentError("electromagnetic restitution must depart the wall at grid precision"))
    return stored
end

function _ye_record_reflection!(
    contacts::Vector{_YeeEMMultiReflectionContact},
    contact::_YeeEMSpecularContact,
    mass::_YeeLayerQ,
    incoming::_YeeLayerQ,
    ideal::_YeeLayerQ,
    outgoing::Union{Nothing,_YeeLayerQ},
)
    wall_heat = mass * (incoming^2 - ideal^2) / 2
    rounding = outgoing === nothing ? zero(ideal) : mass * (outgoing^2 - ideal^2) / 2
    wall_heat >= 0 || throw(ArgumentError("electromagnetic wall must have nonnegative ideal heat"))
    push!(
        contacts,
        _YeeEMMultiReflectionContact((contact, incoming, ideal, outgoing, wall_heat, rounding)),
    )
    return wall_heat - rounding
end

function _ye_record_reflected_contact!(contacts, marker, hit, mass, stored, position_rounding)
    impulse_end = stored === nothing ? hit.departure : stored
    contact = merge(
        marker,
        (
            side = hit.face == 1 ? :left : :right,
            elapsed = hit.elapsed,
            wall_momentum = mass * (hit.incoming - impulse_end),
            position_rounding = position_rounding,
        ),
    )
    return _ye_record_reflection!(contacts, contact, mass, hit.incoming, hit.departure, stored)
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
    wall_policy = st._specular
    wall_policy === nothing &&
        throw(ArgumentError("electromagnetic reflection requires a wall policy"))
    max_contacts = wall_policy.max_contacts
    contacts, legs = if max_contacts > 1
        _YeeEMMultiReflectionContact[], _YeeEMReflectionLeg[]
    elseif coefficients === nothing
        _YeeEMSpecularContact[], nothing
    else
        _YeeEMRestitutionContact[], nothing
    end
    for (s, (ps, candidate, factor)) in enumerate(zip(species, candidates, factors)),
        p in eachindex(ps.weight)

        u = _ye_first_live_kick(st, fields, ps, p, factor, half)
        x, normal = Q(ps.x[1][p]), Q(u[1])
        0 < x < limit ||
            throw(ArgumentError("electromagnetic reflected drift must open in the strict interior"))
        initial_normal = normal
        elapsed = zero(duration)
        accumulated_loss = zero(duration)
        hit_count = 0
        previous = nothing
        marker = (population = s, slot = p, id = ps.id[p], tag = ps.tag[p])
        weight = Q(ps.weight[p])
        mass = zero(limit)
        charge_per_length = Q(ps.q) * weight / delta
        transverse_per_time = ntuple(c -> charge_per_length * Q(u[c+1]), 2)
        while true
            remaining = duration - elapsed
            ideal = x + remaining * normal
            endpoint = 0 < ideal < limit ? _ye_drift_endpoint(T, ideal, limit) : nothing
            face = ideal <= 0 ? 1 : 2
            finish, closed = if endpoint !== nothing
                Q(endpoint), duration
            else
                if hit_count == max_contacts
                    message =
                        max_contacts == 1 ?
                        "specular electromagnetic drift reaches a second wall" :
                        "electromagnetic reflected drift exceeds max_wall_contacts"
                    throw(ArgumentError(message))
                end
                plate = face == 1 ? zero(limit) : limit
                travel = (plate - x) / normal
                0 < travel < remaining || throw(
                    ArgumentError(
                        "specular electromagnetic drift requires a strict interior contact time",
                    ),
                )
                ideal = plate
                hit_count == 0 && (mass = Q(ps.m) * weight)
                plate, elapsed + travel
            end
            segment = map(f -> (closed - elapsed) * f, transverse_per_time)
            _yee_add_transverse_segment!(transverse, x, finish, segment, h, width, twoa2, denom, n)
            if legs !== nothing && (endpoint === nothing || previous !== nothing)
                push!(
                    legs,
                    (
                        population = s,
                        slot = p,
                        opened = elapsed,
                        closed = closed,
                        start = x,
                        ideal_finish = ideal,
                        deposited_finish = finish,
                        normal = normal,
                    ),
                )
            end
            if endpoint !== nothing
                normal_out = if previous === nothing
                    u[1]
                else
                    stored = _ye_store_reflected_normal(T, normal, previous.face)
                    outgoing = Q(stored)
                    last_loss = _ye_record_reflected_contact!(
                        contacts,
                        marker,
                        previous,
                        mass,
                        outgoing,
                        finish - ideal,
                    )
                    if last_loss !== nothing
                        measured = mass * (initial_normal^2 - outgoing^2) / 2
                        measured >= 0 && accumulated_loss + last_loss == measured || throw(
                            ArgumentError("electromagnetic reflected drift wall loss differs"),
                        )
                    end
                    stored
                end
                candidate.x[1][p] = endpoint
                candidate.v[1][p] = normal_out
                candidate.v[2][p] = u[2]
                candidate.v[3][p] = u[3]
                break
            end
            if previous !== nothing
                contacts isa Vector{_YeeEMMultiReflectionContact} ||
                    throw(ArgumentError("multiple contacts require a multi-reflection receipt"))
                accumulated_loss += _ye_record_reflected_contact!(
                    contacts,
                    marker,
                    previous,
                    mass,
                    nothing,
                    zero(limit),
                )
            end
            departure = _ye_reflected_normal(normal, coefficients, face)
            previous = (face = face, elapsed = closed, incoming = normal, departure = departure)
            x, normal, elapsed = finish, departure, closed
            hit_count += 1
        end
    end

    # All exact cumulative cloud differences telescope at their shared wall
    # coordinates before any longitudinal current entry is rounded.
    start = [ps.x[1] for ps in species]
    finish = [ps.x[1] for ps in candidates]
    yee_longitudinal_impulse!(out[1], species, start, finish, st.g, workspace; shape = st.shape)
    _yee_store_transverse_impulse!(out, transverse, T)
    legs === nothing && return contacts
    return (contacts = contacts::Vector{_YeeEMMultiReflectionContact}, legs = legs)
end

function _ye_specular_snapshot(
    ::_YeeEMReflectingWall{C,R},
    time::T,
    fields,
    species,
    contacts::Union{
        Vector{_YeeEMSpecularContact},
        Vector{_YeeEMRestitutionContact},
        _YeeEMMultiReflectionTrace,
    },
) where {C,R,T}
    opening = YeeFields{1,T}(map(copy, fields.E), map(copy, fields.B))
    positions = Vector{T}[collect(ps.x[1]) for ps in species]
    velocities = NTuple{3,Vector{T}}[map(collect, ps.v) for ps in species]
    receipt = if contacts isa Vector{_YeeEMSpecularContact}
        _YeeEMSpecularReceipt{T}(time, opening, positions, velocities, contacts)
    elseif contacts isa Vector{_YeeEMRestitutionContact}
        _YeeEMRestitutionReceipt{T}(time, opening, positions, velocities, contacts)
    else
        _YeeEMMultiReflectionReceipt{T}(
            time,
            opening,
            positions,
            velocities,
            contacts.contacts,
            contacts.legs,
        )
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

function _ye_specular_wall_status(
    receipt::Union{_YeeEMRestitutionReceipt,_YeeEMMultiReflectionReceipt},
)
    z = zero(_YeeLayerQ)
    momentum = heat = rounding = (z, z)
    for entry in receipt.contacts
        contact = entry.contact
        side = contact.side === :left ? 1 : 2
        momentum = Base.setindex(momentum, momentum[side] + contact.wall_momentum, side)
        heat = Base.setindex(heat, heat[side] + entry.wall_heat, side)
        rounding = Base.setindex(rounding, rounding[side] + entry.velocity_rounding_work, side)
    end
    report = (
        contacts = copy(receipt.contacts),
        wall_momentum = momentum,
        wall_work = (z, z),
        wall_heat = heat,
        velocity_rounding_work = rounding,
        wall_energy_transfer = map(-, heat, rounding),
    )
    if receipt isa _YeeEMMultiReflectionReceipt
        return merge(
            report,
            (
                legs = copy(receipt.legs),
                represented_kinetic_loss = sum(report.wall_energy_transfer),
            ),
        )
    end
    return report
end
