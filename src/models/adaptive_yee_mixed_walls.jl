function _aep_mixed_wall_face(face, periodic::Bool)
    if periodic
        face === nothing ||
            throw(ArgumentError("adaptive EMPIC periodic faces require wall_laws=nothing"))
        return nothing
    end
    face === :specular && return :specular
    face isa NamedTuple || throw(ArgumentError("adaptive EMPIC PEC faces require a wall law"))
    law = get(face, :law, nothing)
    if law === :restitution &&
       haskey(face, :coefficient) &&
       (length(face) == 2 || (length(face) == 3 && haskey(face, :tangential)))
        value = face.coefficient
        value isa _AycScalar && isfinite(value) && 0 <= value <= 1 ||
            throw(ArgumentError("adaptive EMPIC restitution coefficient is outside [0, 1]"))
        coefficient = _exact_rational(value)
        tangent = get(face, :tangential, 1)
        tangent isa _AycScalar && isfinite(tangent) && 0 <= tangent <= 1 ||
            throw(ArgumentError("adaptive EMPIC tangential restitution is outside [0, 1]"))
        isone(tangent) && return (; law, coefficient)
        return (; law, coefficient, tangential = _exact_rational(tangent))
    end
    if haskey(face, :temperature) && (
        (law === :thermal && length(face) == 2) ||
        (law === :sheath && length(face) == 3 && haskey(face, :wall_potential))
    )
        values = face.temperature
        values isa NTuple{3,_AycScalar} && all(x -> isfinite(x) && x > 0, values) ||
            throw(ArgumentError("adaptive EMPIC diffuse face needs three positive temperatures"))
        temperature = map(_exact_rational, values)
        law === :thermal && return (; law, temperature)
        voltage = face.wall_potential
        voltage isa _AycScalar && isfinite(voltage) ||
            throw(ArgumentError("adaptive EMPIC sheath potential must be finite"))
        return (; law, temperature, wall_potential = _exact_rational(voltage))
    end
    throw(ArgumentError("adaptive EMPIC wall face requires only its law parameters"))
end

function _aep_mixed_wall_pair(pair, periodic::Bool)
    pair isa Tuple{Any,Any} ||
        throw(ArgumentError("adaptive EMPIC wall_laws requires a lower/upper pair"))
    return ntuple(Val(2)) do i
        _aep_mixed_wall_face(pair[i], periodic)::_AdaptiveYeeMixedWallFace
    end
end

function _aep_mixed_wall_configuration(walls, seed, policy, periodic::NTuple{3,Bool})
    if policy !== :mixed
        walls === nothing ||
            throw(ArgumentError("wall_laws requires the mixed adaptive EMPIC particle boundary"))
        return nothing, nothing
    end
    !all(periodic) || throw(ArgumentError("mixed adaptive EMPIC walls require a PEC face"))
    walls isa Tuple{Any,Any,Any} ||
        throw(ArgumentError("adaptive EMPIC wall_laws requires lower/upper faces for each axis"))
    profile = map(_aep_mixed_wall_pair, walls, periodic)::_AdaptiveYeeMixedWalls
    diffuse = any(profile) do pair
        any(face -> face isa Union{_AdaptiveYeeThermalFace,_AdaptiveYeeSheathFace}, pair)
    end
    if diffuse
        seed === nothing &&
            throw(ArgumentError("adaptive EMPIC diffuse wall laws require wall_seed"))
        return profile, _nonnegative_uint64("wall_seed", seed)
    end
    seed === nothing || throw(ArgumentError("adaptive EMPIC wall_seed requires a diffuse face"))
    return profile, nothing
end

_aep_mixed_face(walls, d, side) = iszero(side) ? nothing : walls[d][_aep_face_index(side)]

_aep_has_sheath(model) =
    model.wall_laws !== nothing &&
    any(pair -> any(face -> face isa _AdaptiveYeeSheathFace, pair), model.wall_laws)

function _aep_check_mixed_drift(walls, velocities)
    velocities === nothing && return nothing
    for d = 1:3, f = 1:2
        all(iszero, velocities[d][f]) && continue
        walls[d][f] isa
        Union{_AdaptiveYeeRoughFace,_AdaptiveYeeThermalFace,_AdaptiveYeeSheathFace} || throw(
            ArgumentError(
                "mixed wall drift requires rough, thermal or sheath material on that face",
            ),
        )
    end
    return nothing
end

function _aep_mixed_slip(model)
    _aep_mixed(model) || return false
    walls = model.wall_laws
    walls === nothing && throw(ArgumentError("mixed wall drift requires face laws"))
    return _aep_drifting_wall(model) ||
           any(pair -> any(face -> face isa _AdaptiveYeeRoughFace, pair), walls)
end

function _aep_mixed_drift(model, sides, d, c)
    model.wall_velocity === nothing && return zero(_CompositeQ)
    return model.wall_velocity[d][_aep_face_index(sides[d])][c]
end

# Each rough face exerts a drag proportional to its midpoint slip.
# Average the admittances over the active rough faces to keep their
# combined coefficient in [0,1] even on a simultaneous edge impact.
function _aep_slip_weights(faces)
    count_rough = count(face -> face isa _AdaptiveYeeRoughFace, faces)
    iszero(count_rough) && return nothing
    return ntuple(Val(3)) do d
        face = faces[d]
        face isa _AdaptiveYeeRoughFace || return zero(_CompositeQ)
        r = face.tangential
        return (1 - r) / (count_rough * (1 + r))
    end
end

function _aep_slip_velocity(model, sides, weights, c, incoming)
    weights === nothing && return incoming
    total = sum(weights)
    drive = zero(_CompositeQ)
    for d = 1:3
        iszero(weights[d]) && continue
        drive += weights[d] * _aep_mixed_drift(model, sides, d, c)
    end
    return ((1 - total) * incoming + 2 * drive) / (1 + total)
end

# Use the same transmission decision for velocity sampling and heat sharing.
# A sheath only acts on an incident normal. A resting or departing normal at
# a different wall's contact stays constrained, without a second impact.
function _aep_mixed_barriers(faces, ps, incoming)
    return ntuple(Val(3)) do d
        face = faces[d]
        face isa _AdaptiveYeeThermalFace && return zero(_CompositeQ)
        face isa _AdaptiveYeeSheathFace || return nothing
        barrier = _exact_rational(ps.q) * face.wall_potential
        _ye_sheath_transmits(_exact_rational(ps.m), incoming[d], barrier) || return nothing
        return barrier
    end
end

function _aep_mixed_passive_velocity(face, side, incoming::_CompositeQ)
    iszero(side) && return incoming
    coefficient =
        face isa Union{_AdaptiveYeeRestitutionFace,_AdaptiveYeeRoughFace} ? face.coefficient :
        one(_CompositeQ)
    return -coefficient * incoming
end

function _aep_mixed_contact_faces(model, point, lengths, periodic, triggering)
    walls = model.wall_laws::_AdaptiveYeeMixedWalls
    touching = _aep_touching_pec_faces(point, lengths, periodic)
    return ntuple(3) do d
        !iszero(triggering[d]) && return triggering[d]
        face = _aep_mixed_face(walls, d, touching[d])
        return face isa _AdaptiveYeeThermalFace ? touching[d] : Int8(0)
    end
end

function _aep_mixed_wall_velocity(
    model::AdaptiveYeeEMPIC{T},
    ps,
    p,
    step,
    population,
    ordinal,
    sides,
    point,
    incoming,
) where {T}
    topology = model.coupling.topology
    touching =
        _aep_touching_pec_faces(point, map(_exact_rational, topology.L), topology.periodic_axes)
    return _yee_mixed_departure(
        T,
        model,
        ps,
        p,
        step,
        population,
        ordinal,
        sides,
        touching,
        incoming,
    )
end

function _yee_mixed_departure(
    ::Type{T},
    model,
    ps,
    p,
    step,
    population,
    ordinal,
    sides,
    touching,
    incoming,
    slot = p,
) where {T}
    walls = model.wall_laws::_AdaptiveYeeMixedWalls
    faces = ntuple(d -> _aep_mixed_face(walls, d, sides[d]), 3)
    barriers = _aep_mixed_barriers(faces, ps, incoming)
    diffuse = count(!isnothing, barriers)
    outgoing = if iszero(diffuse)
        weights = _aep_slip_weights(faces)
        ntuple(Val(3)) do d
            iszero(touching[d]) && return _aep_slip_velocity(model, sides, weights, d, incoming[d])
            return _aep_mixed_passive_velocity(faces[d], sides[d], incoming[d])
        end
    else
        rng = _aep_wall_rng(model, ps, p, step, population, ordinal, slot)
        mass = _exact_rational(ps.m)
        ntuple(Val(3)) do d
            face = faces[d]
            barrier = barriers[d]
            if barrier !== nothing
                face isa Union{_AdaptiveYeeThermalFace,_AdaptiveYeeSheathFace} ||
                    throw(ArgumentError("diffuse barrier requires a thermal or sheath face"))
                normal =
                    _aep_draw_wall_normal(T, rng, face.temperature[d], mass, sides[d], barrier)
                return _exact_rational(normal)
            elseif !iszero(touching[d])
                # Already inward and resting passive normals stay constrained.
                return _aep_mixed_passive_velocity(face, sides[d], incoming[d])
            end
            total = zero(_CompositeQ)
            for j = 1:3
                barriers[j] === nothing && continue
                emitter = faces[j]
                emitter isa Union{_AdaptiveYeeThermalFace,_AdaptiveYeeSheathFace} ||
                    throw(ArgumentError("diffuse wall lacks a tangential temperature"))
                total += emitter.temperature[d]
            end
            temperature = total / diffuse
            centered = _exact_rational(_aep_draw_wall_tangent(T, rng, temperature, mass))
            model.wall_velocity === nothing && return centered
            drift = zero(_CompositeQ)
            for j = 1:3
                barriers[j] === nothing && continue
                drift += _aep_mixed_drift(model, sides, j, d)
            end
            shifted = centered + drift / diffuse
            isfinite(_from_exact(T, shifted)) || throw(
                ArgumentError("adaptive EMPIC mixed tangential velocity is unrepresentable"),
            )
            return shifted
        end
    end
    all(d -> touching[d] * outgoing[d] <= 0, 1:3) ||
        throw(ArgumentError("adaptive EMPIC mixed wall leaves a touched normal pointing outward"))
    return outgoing
end

function _aep_mixed_wall_ledger(model::AdaptiveYeeEMPIC{T}, batches, particles) where {T}
    walls = model.wall_laws::_AdaptiveYeeMixedWalls
    z = zero(_CompositeQ)
    impulse = fill(z, 3, 2, 3)
    heat = fill(z, 2, 3)
    mechanical = model.wall_velocity === nothing ? nothing : fill(z, 2, 3)
    topology = model.coupling.topology
    lengths = map(_exact_rational, topology.L)
    roundoff = z
    contacts = 0
    for events in batches, i in eachindex(events)
        event = events[i]
        event isa _AdaptiveYeeMixedWallEvent ||
            throw(ArgumentError("mixed wall work requires exact contact velocities"))
        s, p = event.population, event.particle
        ps = particles[s]
        mass = _exact_rational(ps.m) * _exact_rational(ps.weight[p])
        incoming, outgoing, sides = event.incoming, event.outgoing, event.sides
        reaction = map((u, v) -> mass * (u - v), incoming, outgoing)
        midpoint = map((u, v) -> (u + v) / 2, incoming, outgoing)
        faces = ntuple(d -> _aep_mixed_face(walls, d, sides[d]), 3)
        barriers = _aep_mixed_barriers(faces, ps, incoming)
        diffuse = count(!isnothing, barriers)
        contacts = Base.checked_add(contacts, count(!iszero, sides))
        weights = iszero(diffuse) ? _aep_slip_weights(faces) : nothing
        touching = _aep_touching_pec_faces(event.point, lengths, topology.periodic_axes)
        for c = 1:3
            assigned = z
            for d = 1:3
                iszero(sides[d]) && continue
                face = _aep_face_index(sides[d])
                speed = _aep_mixed_drift(model, sides, d, c)
                part = if !iszero(touching[c])
                    d == c ? reaction[c] : z
                elseif !iszero(diffuse)
                    barriers[d] === nothing ? z : reaction[c] / diffuse
                elseif weights !== nothing
                    2 * mass * weights[d] * (midpoint[c] - speed)
                else
                    z
                end
                iszero(part) && continue
                assigned += part
                impulse[c, face, d] += part
                heat[face, d] += part * (midpoint[c] - speed)
                mechanical === nothing || (mechanical[face, d] += part * speed)
            end
            assigned == reaction[c] ||
                throw(ArgumentError("adaptive EMPIC mixed wall impulse does not close"))
        end
        if i == lastindex(events) || (events[i+1].population, events[i+1].particle) != (s, p)
            # Only the final drift velocity materializes before the closing kick.
            stored = map(v -> _exact_rational(_from_exact(T, v)), outgoing)
            roundoff += sum(map((v, u) -> mass * (v - u) * (v + u) / 2, stored, outgoing))
        end
    end
    wall_heat = sum(heat)
    driven = mechanical === nothing ? z : sum(mechanical)
    ledger = (
        wall_contact_count = contacts,
        wall_vector_impulse = ntuple(d -> ntuple(f -> ntuple(c -> impulse[c, f, d], 3), 2), 3),
        wall_heat_by_face = ntuple(d -> (heat[1, d], heat[2, d]), 3),
        wall_heat = wall_heat,
        wall_work = -wall_heat - driven,
        wall_velocity_roundoff_work = roundoff,
    )
    mechanical === nothing && return ledger
    return merge(
        ledger,
        (
            wall_mechanical_energy = driven,
            wall_mechanical_energy_by_face = ntuple(d -> (mechanical[1, d], mechanical[2, d]), 3),
        ),
    )
end

function _aep_mixed_wall_receipts(model, events, particles)
    ledger = _aep_mixed_wall_ledger(model, (events,), particles)
    impulse = ledger.wall_vector_impulse
    return merge(
        ledger,
        (
            wall_impulse = ntuple(d -> (impulse[d][1][d], impulse[d][2][d]), 3),
            wall_events = deepcopy(events),
        ),
    )
end
