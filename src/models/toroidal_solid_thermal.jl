struct _TSEThermalWall{T}
    temperature::Union{T,Tuple{Vararg{T}}}
    seed::UInt64
end

const _TSEThermalContact{T} = @NamedTuple{
    population::Int,
    slot::Int,
    facet::Int,
    ordinal::Int,
    elapsed::_CompositeQ,
    time_width::_CompositeQ,
    sample::NTuple{3,T},
}

const _TSEThermoCollectorContact{T} = @NamedTuple{
    address::_TSEThermalContact{T},
    id::UInt64,
    tag::UInt32,
    meridian::NTuple{2,_CompositeQ},
    incoming_ell::_CompositeQ,
    outgoing_ell::_CompositeQ,
}

function _tse_thermal_wall(::Type{T}, boundary, input, seed, facets) where {T}
    if boundary !== :thermal
        input === nothing && seed === nothing || throw(
            ArgumentError(
                "solid toroidal wall temperature and seed require particle_boundary=:thermal",
            ),
        )
        return nothing
    end
    seed isa Integer && !(seed isa Bool) ||
        throw(ArgumentError("solid toroidal thermal wall requires an integer wall_seed"))
    thermal_energy(value) =
        _require_finite_positive_real("solid toroidal wall temperature", value, T)
    temperature = if input isa Real
        thermal_energy(input)
    else
        input isa Union{AbstractVector,Tuple} &&
            length(input) == facets &&
            all(value -> value isa Real, input) || throw(
            ArgumentError("solid toroidal thermal wall requires a temperature or one per facet"),
        )
        input isa AbstractVector && Base.require_one_based_indexing(input)
        Tuple(thermal_energy(value) for value in input)
    end
    return _TSEThermalWall{T}(temperature, _nonnegative_uint64("solid toroidal wall_seed", seed))
end

_tse_thermal_temperature(wall::_TSEThermalWall{T}, face) where {T} =
    wall.temperature isa T ? wall.temperature : wall.temperature[face]

function _tse_thermal_rng(wall::_TSEThermalWall, step, population, slot, face, ordinal, lane)
    seed = _combine_seed(wall.seed, 0x7473655f74686572)
    for address in (step, population, slot, face, ordinal, lane)
        seed = _combine_seed(seed, UInt64(address))
    end
    return Random.Xoshiro(seed)
end

function _tse_thermal_sample(::Type{T}, wall, step, population, slot, face, ordinal, mass) where {T}
    temperature = _exact_rational(_tse_thermal_temperature(wall, face))
    rng(lane) = _tse_thermal_rng(wall, step, population, slot, face, ordinal, lane)
    normal = _ye_thermal_normal(
        T,
        _ye_thermal_open_uniform(rng(1)),
        temperature,
        mass,
        "solid toroidal thermal wall",
    )
    poloidal = _ye_thermal_tangent(T, rng(2), temperature, mass, "solid toroidal thermal wall")
    toroidal = _ye_thermal_tangent(T, rng(3), temperature, mass, "solid toroidal thermal wall")
    return normal, poloidal, toroidal
end

function _tse_thermal_departure(
    ::Type{T},
    normal,
    incoming,
    material,
    leg,
    ell,
    R,
    anchor,
    face,
    ordinal,
    elapsed,
    time_width,
) where {T}
    Q = _exact_rational
    outward = _tsm_dot(normal, incoming)
    outward > 0 ||
        throw(ArgumentError("solid toroidal represented thermal incidence must point outward"))
    sampled = _tse_thermal_sample(
        T,
        material.thermal,
        material.step,
        material.population,
        material.slot,
        face,
        ordinal,
        material.particle_mass,
    )
    speed, poloidal, toroidal = map(Q, sampled)
    nr, nz = normal
    norm2 = nr^2 + nz^2
    numerator = (-speed * nr - poloidal * nz, -speed * nz + poloidal * nr)
    outgoing = map(numerator) do value
        _sqrt_from_exact(T, value^2 / norm2, Int128(0), RoundNearest, value < 0)
    end
    all(isfinite, outgoing) ||
        throw(ArgumentError("solid toroidal thermal release is unrepresentable"))
    velocity = map(Q, outgoing)
    _tsm_dot(normal, velocity) < 0 ||
        throw(ArgumentError("solid toroidal stored thermal release must point inward"))
    phi = ell / R
    incoming_normal2 = outward^2 / norm2
    heat = (
        (incoming_normal2 - speed^2) / 2,
        (sum(abs2, incoming) - incoming_normal2 - poloidal^2) / 2,
        (phi^2 - toroidal^2) / 2,
    )
    actual = (leg.u^2 + leg.w^2 + leg.vphi^2 - sum(abs2, velocity) - toroidal^2) / 2
    impulse = (map(-, incoming, velocity)..., phi - toroidal)
    next_ell = R * toroidal
    contact = _TSEThermalContact{T}((
        material.population,
        material.slot,
        face,
        ordinal,
        elapsed,
        time_width,
        sampled,
    ))
    _tse_record_thermal_contact!(material.events, material, contact, anchor, ell, next_ell)
    return (; outgoing, impulse, angular_impulse = ell - next_ell, heat, next_ell, actual)
end

function _tse_record_thermal_contact!(
    events::Vector{_TSEThermalContact{T}},
    material,
    contact,
    anchor,
    ell,
    next_ell,
) where {T}
    push!(events, contact)
    return nothing
end

function _tse_record_thermal_contact!(
    events::Vector{_TSEThermoCollectorContact{T}},
    material,
    contact,
    anchor,
    ell,
    next_ell,
) where {T}
    push!(
        events,
        _TSEThermoCollectorContact{T}((contact, material.id, material.tag, anchor, ell, next_ell)),
    )
    return nothing
end
