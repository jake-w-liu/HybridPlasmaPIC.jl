struct _YeeEMPlateContact{V<:Union{_YeeLayerQ,NTuple{3,_YeeLayerQ}}}
    face::Int
    elapsed::_YeeLayerQ
    ordinal::Int
    incoming::V
    departure::V
end

_ye_reflected_normal(normal, ::Nothing, face) = -normal
_ye_reflected_normal(normal, coefficients::NTuple{2,_YeeLayerQ}, face) =
    -coefficients[face] * normal

@inline _ye_mixed_plate_lane(seed::UInt64, lane::Int) =
    Random.Xoshiro(_combine_seed(seed, UInt64(lane)))

# Derive the immutable seed before the tangential draw closure is built.
@inline function _ye_mixed_plate_seed(wall_seed::UInt64, keys)
    seed = _combine_seed(wall_seed, 0x7965655f77616c6c)
    for key in keys
        seed = _combine_seed(seed, UInt64(key))
    end
    return seed
end

# A zero-thickness, prescribed electrostatic sheath. The represented edge
# velocity and the bare particle mass decide access, even for a zero-weight
# tracer. A turning point at the material (zero crossing flux) reflects.
_ye_sheath_transmits(mass, normal, barrier) = mass * normal^2 > 2 * barrier

function _ye_sheath_normal(::Type{T}, u, temperature, mass, barrier) where {T}
    # For an attractive wall the normal energy at emission must exceed
    # -qV. The outward thermal flux is exponential in that energy, so the
    # conditional excess is exponential too. For qV>0 the sheath adds qV
    # during escape. Round only the final edge speed.
    barrier > 0 || return _ye_thermal_normal(T, u, temperature, mass, "thermal wall")
    speed2 = (_exact_rational(-2 * log(u)) * temperature + 2 * barrier) / mass
    speed = _sqrt_from_exact(T, speed2)
    isfinite(speed) &&
        _stored_positive(speed) &&
        _ye_sheath_transmits(mass, _exact_rational(speed), barrier) ||
        throw(ArgumentError("thermal release above the sheath barrier is unrepresentable"))
    return speed
end

function _ye_mixed_plate_departure(
    ::Type{T},
    mixed,
    marker,
    step,
    ordinal,
    face,
    normal,
    tangent,
    mass,
    charge,
) where {T}
    Q = _exact_rational
    law = mixed.laws[face]
    if law isa Symbol
        law === :specular || throw(ArgumentError("invalid electromagnetic plate law"))
        return -normal, tangent
    end
    if haskey(law, :coefficient)
        departure = -Q(law.coefficient) * normal
        haskey(law, :tangential) || return departure, tangent
        # The rough law acts on the stored tangents. Scaling by a coefficient in
        # [0, 1) and rounding once to nearest cannot increase either magnitude.
        factor = Q(law.tangential)
        outgoing = map(v -> _from_exact(T, factor * Q(v)), tangent)
        sum(v -> Q(v)^2, outgoing) <= sum(v -> Q(v)^2, tangent) ||
            throw(ArgumentError("tangential electromagnetic restitution must remain passive"))
        return departure, outgoing
    end
    barrier = _ye_sheath_plate(law) ? Q(charge) * Q(law.wall_potential) : zero(mass)
    if barrier > 0 && !_ye_sheath_transmits(mass, normal, barrier)
        return -normal, tangent
    end
    wall_seed = mixed.seed
    wall_seed isa UInt64 || throw(ArgumentError("diffuse electromagnetic plate is missing a seed"))
    keys = (step, marker.population, marker.slot, marker.id, ordinal, face)
    seed = _ye_mixed_plate_seed(wall_seed, keys)
    temperature = map(Q, law.temperature)
    u = _ye_thermal_open_uniform(_ye_mixed_plate_lane(seed, 1))
    speed = _ye_sheath_normal(T, u, temperature[1], mass, barrier)
    drift = get(law, :drift, (zero(T), zero(T)))
    outgoing = ntuple(Val(2)) do d
        lane = d + 1
        centered = _ye_thermal_tangent(
            T,
            _ye_mixed_plate_lane(seed, lane),
            temperature[lane],
            mass,
            "thermal wall",
        )
        return _ye_thermal_drifted_tangent(T, centered, drift[d], "thermal wall")
    end
    return (face == 1 ? Q(speed) : -Q(speed)), outgoing
end

function _ye_relativistic_thermal_departure(
    ::Type{T},
    mixed,
    marker,
    step,
    face,
    normal,
    tangent,
    c,
    mass,
) where {T}
    Q = _exact_rational
    law = mixed.laws[face]
    c2 = Q(c)^2
    if law === :specular
        gamma2 = c2 / (c2 - normal^2 - sum(value -> Q(value)^2, tangent))
        velocity = (_ye_store_reflected_normal(T, -normal, face), tangent...)
        return velocity, gamma2
    end

    # Normal flux weights the isotropic momentum density by v_n. In terms
    # of y = γ - 1 its radial density is y(y+2) exp(-y/θ), a mixture of
    # Gamma(2, θ) and Gamma(3, θ). The hemisphere cosine has density 2μ.
    θ = Q(law.temperature) / (mass * c2)
    seed = _combine_seed(mixed.seed, 0x7965656a7574746e)
    for key in (step, marker.population, marker.slot, marker.id, face)
        seed = _combine_seed(seed, UInt64(key))
    end
    rng = Random.Xoshiro(seed)
    third = Q(_ye_thermal_open_uniform(rng)) < θ / (1 + θ)
    radial = Q(-log(_ye_thermal_open_uniform(rng))) + Q(-log(_ye_thermal_open_uniform(rng)))
    third && (radial += Q(-log(_ye_thermal_open_uniform(rng))))
    y = θ * radial
    ideal_gamma2 = (1 + y)^2
    speed2 = c2 * y * (2 + y) / ideal_gamma2
    normal_fraction2 = Q(_ye_thermal_open_uniform(rng))
    sine, cosine = sincospi(2 * _ye_thermal_open_uniform(rng))
    sin2, cos2 = Q(sine)^2, Q(cosine)^2
    tangential_fraction2 = (1 - normal_fraction2) / (sin2 + cos2)
    fractions = (normal_fraction2, tangential_fraction2 * cos2, tangential_fraction2 * sin2)
    signs = (face == 2, signbit(cosine), signbit(sine))
    materialize(mode) =
        ntuple(Val(3)) do d
            _sqrt_from_exact(T, speed2 * fractions[d], Int128(0), mode, signs[d])
        end
    outgoing = materialize(RoundNearest)
    if sum(v -> Q(v)^2, outgoing) >= c2
        outgoing = materialize(RoundToZero)
    end
    _ye_store_reflected_normal(T, Q(outgoing[1]), face)
    return outgoing, ideal_gamma2
end

function _ye_record_relativistic_thermal!(
    contacts,
    marker,
    hit::_YeeEMPlateContact{NTuple{3,_YeeLayerQ}},
    mass,
    outgoing,
    c,
    law,
    ideal_gamma2,
    position_rounding,
)
    c2 = _exact_rational(c)^2
    before2, after2 = sum(abs2, hit.incoming), sum(abs2, outgoing)
    outgoing == hit.departure && max(before2, after2) < c2 && ideal_gamma2 >= 1 ||
        throw(ArgumentError("relativistic thermal contact must be subluminal"))
    gamma_squared = (c2 / (c2 - before2), ideal_gamma2, c2 / (c2 - after2))
    push!(
        contacts,
        merge(
            marker,
            (;
                side = hit.face == 1 ? :left : :right,
                law = law,
                elapsed = hit.elapsed,
                incoming = hit.incoming,
                outgoing,
                gamma_squared,
                weighted_mass = mass,
                position_rounding,
            ),
        ),
    )
    return nothing
end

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

function _ye_record_reflected_contact!(
    contacts,
    marker,
    hit::_YeeEMPlateContact{_YeeLayerQ},
    mass,
    stored,
    position_rounding,
)
    contacts isa Union{
        Vector{_YeeEMSpecularContact},
        Vector{_YeeEMRestitutionContact},
        Vector{_YeeEMMultiReflectionContact},
    } && (stored === nothing || stored isa _YeeLayerQ) ||
        throw(ArgumentError("electromagnetic normal wall contact differs from its receipt"))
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

function _ye_record_reflected_contact!(
    contacts,
    marker,
    hit::_YeeEMPlateContact{NTuple{3,_YeeLayerQ}},
    mass,
    stored,
    position_rounding,
)
    contacts isa Vector{_YeeEMMixedReflectionContact} &&
        (stored === nothing || stored isa NTuple{3,_YeeLayerQ}) ||
        throw(ArgumentError("electromagnetic Cartesian wall contact differs from its receipt"))
    velocity = stored === nothing ? hit.departure : stored
    impulse = map((u, v) -> mass * (u - v), hit.incoming, velocity)
    heat = mass * (sum(abs2, hit.incoming) - sum(abs2, hit.departure)) / 2
    rounding = mass * (sum(abs2, velocity) - sum(abs2, hit.departure)) / 2
    contact = merge(
        marker,
        (
            side = hit.face == 1 ? :left : :right,
            elapsed = hit.elapsed,
            wall_momentum = impulse[1],
            position_rounding = position_rounding,
        ),
    )
    push!(
        contacts,
        (
            contact = contact,
            ordinal = hit.ordinal,
            incoming = hit.incoming,
            ideal_outgoing = hit.departure,
            stored_outgoing = stored,
            wall_impulse = impulse,
            wall_heat = heat,
            velocity_rounding_work = rounding,
        ),
    )
    return heat - rounding
end

function _ye_record_relativistic_specular!(
    contacts::Vector{_YeeEMRelativisticSpecularContact},
    marker,
    hit::_YeeEMPlateContact{_YeeLayerQ},
    mass,
    stored,
    tangent,
    c,
    position_rounding,
)
    Q = _exact_rational
    Q(stored) == hit.departure == -hit.incoming ||
        throw(ArgumentError("relativistic specular contact must reverse normal speed exactly"))
    c2 = Q(c)^2
    speed2 = hit.incoming^2 + sum(value -> Q(value)^2, tangent)
    speed2 < c2 || throw(ArgumentError("relativistic wall contact must have |v| < c"))
    contact = merge(
        marker,
        (
            side = hit.face == 1 ? :left : :right,
            elapsed = hit.elapsed,
            momentum_coefficient = 2 * mass * hit.incoming,
            gamma_squared = c2 / (c2 - speed2),
            position_rounding = position_rounding,
        ),
    )
    push!(contacts, contact)
    return nothing
end

function _ye_relativistic_restitution_departure(
    ::Type{T},
    normal,
    tangent,
    c,
    coefficient,
    face,
) where {T}
    isone(coefficient) && return (_ye_store_reflected_normal(T, -normal, face), tangent...)
    Q = _exact_rational
    incoming = (normal, map(Q, tangent)...)
    c2 = Q(c)^2
    speed2 = sum(abs2, incoming)
    speed2 < c2 || throw(ArgumentError("relativistic wall contact must have |v| < c"))
    # Projection in proper velocity is a common scale on the Cartesian
    # coordinates after contracting the signed normal. This ratio is γ0²/γi².
    projected = (-coefficient * normal, incoming[2], incoming[3])
    scale2 = c2 / (c2 - (1 - coefficient^2) * normal^2)
    signs = (normal > 0, signbit(tangent[1]), signbit(tangent[2]))
    materialize(mode) =
        ntuple(Val(3)) do d
            _sqrt_from_exact(T, projected[d]^2 * scale2, Int128(0), mode, signs[d])
        end
    outgoing = materialize(RoundNearest)
    if sum(v -> Q(v)^2, outgoing) > speed2
        # Independent component rounding may exceed the incoming speed when
        # one plate removes less energy than one velocity quantum. Rounding
        # magnitudes toward zero bounds the stored speed by the ideal speed.
        outgoing = materialize(RoundToZero)
    end
    normal_out = outgoing[1]
    (face == 1 ? _stored_positive(normal_out) : _stored_positive(-normal_out)) ||
        throw(ArgumentError("relativistic restitution must depart the wall at grid precision"))
    return outgoing
end

function _ye_record_relativistic_restitution!(
    contacts::Vector{_YeeEMRelativisticRestitutionContact},
    marker,
    hit::_YeeEMPlateContact{NTuple{3,_YeeLayerQ}},
    mass,
    outgoing,
    c,
    coefficient,
    position_rounding,
)
    c2 = _exact_rational(c)^2
    before2, after2 = sum(abs2, hit.incoming), sum(abs2, outgoing)
    outgoing == hit.departure && after2 <= before2 < c2 ||
        throw(ArgumentError("relativistic restitution must remain passive and subluminal"))
    gamma0 = c2 / (c2 - before2)
    gamma_ideal = (c2 - (1 - coefficient^2) * hit.incoming[1]^2) / (c2 - before2)
    gamma_after = c2 / (c2 - after2)
    contact = merge(
        marker,
        (
            side = hit.face == 1 ? :left : :right,
            elapsed = hit.elapsed,
            coefficient = coefficient,
            incoming = hit.incoming,
            outgoing = outgoing,
            gamma_squared = (gamma0, gamma_ideal, gamma_after),
            weighted_mass = mass,
            position_rounding = position_rounding,
        ),
    )
    push!(contacts, contact)
    return nothing
end

function _ye_record_reflection_leg!(legs::Vector{_YeeEMReflectionLeg}, geometry, normal, tangent)
    push!(legs, merge(geometry, (; normal)))
    return nothing
end

function _ye_record_reflection_leg!(
    legs::Vector{_YeeEMMixedReflectionLeg},
    geometry,
    normal,
    tangent,
)
    push!(legs, merge(geometry, (velocity = (normal, map(_exact_rational, tangent)...),)))
    return nothing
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
    outgoing === nothing &&
        throw(ArgumentError("single-contact restitution needs a stored outgoing velocity"))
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

# Carry each exact contact into the current path before applying its wall law.
function _ye_specular_drift!(
    out,
    workspace,
    st::YeeElectromagneticPIC{T},
    species,
    candidates,
    fields,
    factors,
    duration,
    step::Int,
) where {T}
    Q = _exact_rational
    limit, delta = Q(st.g.L[1]), Q(st.g.dx[1])
    kicks = _ye_half_kicks(st, factors, duration / 2)
    path, transverse = _YeeCloudPath(st.g, st.shape), _YeeTransverseSums(st.g.n[1])
    restitution = _ye_restitution_coefficients(st)
    coefficients = restitution === nothing ? nothing : map(Q, restitution)
    relativistic_restitution = st.relativistic && coefficients !== nothing
    wall_policy = st._specular
    wall_policy === nothing &&
        throw(ArgumentError("electromagnetic reflection requires a wall policy"))
    max_contacts = wall_policy.max_contacts
    mixed = wall_policy.mixed
    relativistic_thermal = st.relativistic && mixed !== nothing
    contacts, legs = if relativistic_thermal
        _YeeEMRelativisticThermalContact[], nothing
    elseif mixed !== nothing
        _YeeEMMixedReflectionContact[], _YeeEMMixedReflectionLeg[]
    elseif max_contacts > 1
        _YeeEMMultiReflectionContact[], _YeeEMReflectionLeg[]
    elseif relativistic_restitution
        _YeeEMRelativisticRestitutionContact[], nothing
    elseif st.relativistic
        _YeeEMRelativisticSpecularContact[], nothing
    elseif coefficients === nothing
        _YeeEMSpecularContact[], nothing
    else
        _YeeEMRestitutionContact[], nothing
    end
    for (s, (ps, candidate, kick)) in enumerate(zip(species, candidates, kicks)),
        p in eachindex(ps.weight)

        u = _ye_first_live_kick(st, kick, fields, ps, p)
        x, normal = Q(ps.x[1][p]), Q(u[1])
        0 < x < limit ||
            throw(ArgumentError("electromagnetic reflected drift must open in the strict interior"))
        initial_normal = normal
        tangent = (u[2], u[3])
        initial_tangent = tangent
        elapsed = zero(duration)
        accumulated_loss = zero(duration)
        hit_count = 0
        previous = nothing
        thermal_gamma2 = zero(duration)
        marker = (population = s, slot = p, id = ps.id[p], tag = ps.tag[p])
        weight = Q(ps.weight[p])
        mass = zero(limit)
        charge_per_length = Q(ps.q) * weight / delta
        transverse_per_time = map(v -> charge_per_length * Q(v), tangent)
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
            all(iszero, segment) || _yee_add_transverse_segment!(
                number -> map(number, segment),
                transverse,
                path,
                x,
                finish,
            )
            if legs !== nothing && (endpoint === nothing || previous !== nothing)
                _ye_record_reflection_leg!(
                    legs,
                    (
                        population = s,
                        slot = p,
                        opened = elapsed,
                        closed = closed,
                        start = x,
                        ideal_finish = ideal,
                        deposited_finish = finish,
                    ),
                    normal,
                    tangent,
                )
            end
            if endpoint !== nothing
                normal_out = if previous === nothing
                    u[1]
                else
                    stored = _ye_store_reflected_normal(T, normal, previous.face)
                    # Tangents are the stored results of the opening kick or
                    # the last contact. Only the normal is materialized here.
                    outgoing = if previous isa _YeeEMPlateContact{_YeeLayerQ}
                        Q(stored)
                    else
                        (Q(stored), map(Q, tangent)...)
                    end
                    last_loss = if relativistic_thermal
                        plate_law = mixed.laws[previous.face]
                        law = plate_law === :specular ? :specular : :thermal
                        _ye_record_relativistic_thermal!(
                            contacts,
                            marker,
                            previous,
                            mass,
                            outgoing,
                            st.c,
                            law,
                            thermal_gamma2,
                            finish - ideal,
                        )
                    elseif relativistic_restitution
                        _ye_record_relativistic_restitution!(
                            contacts,
                            marker,
                            previous,
                            mass,
                            outgoing,
                            st.c,
                            coefficients[previous.face],
                            finish - ideal,
                        )
                    elseif contacts isa Vector{_YeeEMRelativisticSpecularContact}
                        _ye_record_relativistic_specular!(
                            contacts,
                            marker,
                            previous,
                            mass,
                            stored,
                            tangent,
                            st.c,
                            finish - ideal,
                        )
                    else
                        _ye_record_reflected_contact!(
                            contacts,
                            marker,
                            previous,
                            mass,
                            outgoing,
                            finish - ideal,
                        )
                    end
                    if last_loss !== nothing
                        measured = if outgoing isa _YeeLayerQ
                            mass * (initial_normal^2 - Q(stored)^2) / 2
                        else
                            start_velocity = (initial_normal, map(Q, initial_tangent)...)
                            mass * (sum(abs2, start_velocity) - sum(abs2, outgoing)) / 2
                        end
                        (mixed !== nothing || measured >= 0) &&
                            accumulated_loss + last_loss == measured || throw(
                            ArgumentError("electromagnetic reflected drift wall loss differs"),
                        )
                    end
                    stored
                end
                candidate.x[1][p] = endpoint
                candidate.v[1][p] = normal_out
                candidate.v[2][p], candidate.v[3][p] = tangent
                break
            end
            if previous !== nothing
                contacts isa
                Union{Vector{_YeeEMMultiReflectionContact},Vector{_YeeEMMixedReflectionContact}} ||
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
            ordinal = hit_count + 1
            if mixed === nothing && !relativistic_restitution
                departure = _ye_reflected_normal(normal, coefficients, face)
                previous = _YeeEMPlateContact(face, closed, ordinal, normal, departure)
            else
                departure, next_tangent = if relativistic_thermal
                    velocity, thermal_gamma2 = _ye_relativistic_thermal_departure(
                        T,
                        mixed,
                        marker,
                        step,
                        face,
                        normal,
                        tangent,
                        st.c,
                        Q(ps.m),
                    )
                    (Q(velocity[1]), (velocity[2], velocity[3]))
                elseif relativistic_restitution
                    velocity = _ye_relativistic_restitution_departure(
                        T,
                        normal,
                        tangent,
                        st.c,
                        coefficients[face],
                        face,
                    )
                    (Q(velocity[1]), (velocity[2], velocity[3]))
                else
                    _ye_mixed_plate_departure(
                        T,
                        mixed,
                        marker,
                        step,
                        ordinal,
                        face,
                        normal,
                        tangent,
                        Q(ps.m),
                        ps.q,
                    )
                end
                previous = _YeeEMPlateContact(
                    face,
                    closed,
                    ordinal,
                    (normal, map(Q, tangent)...),
                    (departure, map(Q, next_tangent)...),
                )
                tangent = next_tangent
                transverse_per_time = map(v -> charge_per_length * Q(v), tangent)
            end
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
    if mixed !== nothing
        return (
            contacts = contacts::Vector{_YeeEMMixedReflectionContact},
            legs = legs::Vector{_YeeEMMixedReflectionLeg},
        )
    end
    return (contacts = contacts::Vector{_YeeEMMultiReflectionContact}, legs = legs)
end

function _ye_relativistic_wall_momentum(
    ::Type{T},
    contacts::Vector{_YeeEMRelativisticSpecularContact},
) where {T}
    wall_momentum = ntuple(2) do i
        side = i == 1 ? :left : :right
        rational = zero(_YeeLayerQ)
        radicands, coefficients = _YeeLayerQ[], _YeeLayerQ[]
        for contact in contacts
            contact.side === side || continue
            a, r = contact.momentum_coefficient, contact.gamma_squared
            iszero(a) && continue
            root = _relativistic_rational_sqrt(r)
            if root === nothing
                push!(radicands, r)
                push!(coefficients, a)
            else
                rational += a * root
            end
        end
        return _finish_relativistic_energy(T, rational, radicands, coefficients)
    end
    all(isfinite, wall_momentum) ||
        throw(ArgumentError("relativistic specular wall momentum must round finite"))
    return wall_momentum
end

function _ye_relativistic_contact_balance(
    c::T,
    contacts::Union{
        Vector{_YeeEMRelativisticRestitutionContact},
        Vector{_YeeEMRelativisticThermalContact},
    },
) where {T}
    c2 = _exact_rational(c)^2
    z = zero(_YeeLayerQ)
    empty = ntuple(_ -> z, Val(6))
    plates = ntuple(Val(2)) do i
        side = i == 1 ? :left : :right
        grouped = Dict{_YeeLayerQ,NTuple{6,_YeeLayerQ}}()
        for contact in contacts
            contact.side === side || continue
            mass = contact.weighted_mass
            iszero(mass) && continue
            rest_energy = mass * c2
            p0 = map(value -> mass * value, contact.incoming)
            p1 = map(value -> -mass * value, contact.outgoing)
            # The six rows are wall momentum, ideal heat, signed velocity
            # rounding work and represented energy transfer. Each endpoint
            # multiplies its own exact Lorentz radical.
            weights = (
                (p0..., rest_energy, z, rest_energy),
                (z, z, z, -rest_energy, -rest_energy, z),
                (p1..., z, rest_energy, -rest_energy),
            )
            for (radicand, terms) in zip(contact.gamma_squared, weights)
                grouped[radicand] = map(+, get(grouped, radicand, empty), terms)
            end
        end
        rational = empty
        radicands, coefficients = _YeeLayerQ[], NTuple{6,_YeeLayerQ}[]
        for (radicand, terms) in grouped
            all(iszero, terms) && continue
            root = _relativistic_rational_sqrt(radicand)
            if root === nothing
                push!(radicands, radicand)
                push!(coefficients, terms)
            else
                rational = map((a, b) -> a + b * root, rational, terms)
            end
        end
        return map(rational, ntuple(identity, Val(6))) do offset, d
            _finish_relativistic_energy(T, offset, radicands, [x[d] for x in coefficients])
        end
    end
    all(plate -> all(isfinite, plate), plates) ||
        throw(ArgumentError("relativistic wall impulse and energy must round finite"))
    return (
        wall_impulse = map(x -> (x[1], x[2], x[3]), plates),
        wall_heat = map(x -> x[4], plates),
        velocity_rounding_work = map(x -> x[5], plates),
        wall_energy_transfer = map(x -> x[6], plates),
    )
end

function _ye_drift_opening(time::T, fields, species) where {T}
    opening = YeeFields{1,T}(map(copy, fields.E), map(copy, fields.B))
    positions = Vector{T}[collect(ps.x[1]) for ps in species]
    velocities = NTuple{3,Vector{T}}[map(collect, ps.v) for ps in species]
    return (; time, fields = opening, positions, velocities)
end

function _ye_specular_snapshot(
    ::_YeeEMReflectingWall{C,R},
    time::T,
    fields,
    species,
    contacts::Union{
        Vector{_YeeEMSpecularContact},
        Vector{_YeeEMRelativisticSpecularContact},
        Vector{_YeeEMRelativisticRestitutionContact},
        Vector{_YeeEMRelativisticThermalContact},
        Vector{_YeeEMRestitutionContact},
        _YeeEMMultiReflectionTrace,
        _YeeEMMixedReflectionTrace,
    },
    c::T,
) where {C,R,T}
    state = _ye_drift_opening(time, fields, species)
    opening, positions, velocities = state.fields, state.positions, state.velocities
    receipt = if contacts isa Vector{_YeeEMSpecularContact}
        _YeeEMSpecularReceipt{T}(time, opening, positions, velocities, contacts)
    elseif contacts isa Vector{_YeeEMRelativisticSpecularContact}
        momentum = _ye_relativistic_wall_momentum(T, contacts)
        _YeeEMRelativisticSpecularReceipt{T}(
            time,
            opening,
            positions,
            velocities,
            contacts,
            momentum,
        )
    elseif contacts isa Vector{_YeeEMRelativisticRestitutionContact}
        balance = _ye_relativistic_contact_balance(c, contacts)
        _YeeEMRelativisticRestitutionReceipt{T}(
            time,
            opening,
            positions,
            velocities,
            contacts,
            balance,
        )
    elseif contacts isa Vector{_YeeEMRelativisticThermalContact}
        balance = _ye_relativistic_contact_balance(c, contacts)
        _YeeEMRelativisticThermalReceipt{T}(time, opening, positions, velocities, contacts, balance)
    elseif contacts isa Vector{_YeeEMRestitutionContact}
        _YeeEMRestitutionReceipt{T}(time, opening, positions, velocities, contacts)
    elseif contacts isa _YeeEMMixedReflectionTrace
        _YeeEMMixedReflectionReceipt{T}(
            time,
            opening,
            positions,
            velocities,
            contacts.contacts,
            contacts.legs,
        )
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

function _ye_specular_wall_status(receipt::_YeeEMRelativisticSpecularReceipt)
    z = zero(_YeeLayerQ)
    return (
        contacts = copy(receipt.contacts),
        wall_momentum = receipt.wall_momentum,
        wall_work = (z, z),
    )
end

function _ye_specular_wall_status(
    receipt::Union{_YeeEMRelativisticRestitutionReceipt,_YeeEMRelativisticThermalReceipt},
)
    z = zero(_YeeLayerQ)
    return (;
        contacts = copy(receipt.contacts),
        wall_momentum = map(first, receipt.balance.wall_impulse),
        wall_work = (z, z),
        receipt.balance...,
    )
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

function _ye_specular_wall_status(receipt::_YeeEMMixedReflectionReceipt)
    z = zero(_YeeLayerQ)
    impulse = ((z, z, z), (z, z, z))
    heat = rounding = (z, z)
    for entry in receipt.contacts
        side = entry.contact.side === :left ? 1 : 2
        impulse = Base.setindex(impulse, map(+, impulse[side], entry.wall_impulse), side)
        heat = Base.setindex(heat, heat[side] + entry.wall_heat, side)
        rounding = Base.setindex(rounding, rounding[side] + entry.velocity_rounding_work, side)
    end
    transfer = map(-, heat, rounding)
    return (
        contacts = copy(receipt.contacts),
        legs = copy(receipt.legs),
        wall_momentum = map(first, impulse),
        wall_vector_impulse = impulse,
        wall_work = (z, z),
        wall_heat = heat,
        velocity_rounding_work = rounding,
        wall_energy_transfer = transfer,
        represented_kinetic_loss = sum(transfer),
    )
end
