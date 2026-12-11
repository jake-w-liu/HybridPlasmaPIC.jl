struct _TAHAnnulusThermal{T}
    temperature::NTuple{2,T}
    seed::UInt64
    angular_velocity::NTuple{2,T}
end

struct _TAHThermalFlight{T}
    wall::_TAHAnnulusThermal{T}
    mass::_CompositeQ
    step::Int
    population::Int
    marker::Int
    id::UInt64
end

struct _TAHThermalDriftEvent{T}
    contact::_TAHSpecularDriftEvent{T}
    specific_ion_heat::_CompositeQ
end

_tah_drift_events(::Type{T}, ::_TAHThermalFlight{T}) where {T} = _TAHThermalDriftEvent{T}[]
_tah_drift_event(event, heat, ::_TAHThermalFlight) = _TAHThermalDriftEvent(event, heat)

function _tah_thermal_seed(seed)
    seed isa Integer || throw(ArgumentError("annular thermal walls require an integer wall_seed"))
    return _nonnegative_uint64("annular wall seed", seed)
end

function _tah_thermal_angular_velocity(::Type{T}, value::Real) where {T}
    stored = _require_finite_real("annular wall angular velocity", value, T)
    stored_zero = _particle_stored_zero(stored)
    _particle_stored_zero(value) ||
        !stored_zero ||
        throw(ArgumentError("nonzero annular wall angular velocity disappears on conversion"))
    return stored_zero ? zero(T) : stored
end

function _tah_thermal_wall(::Type{T}, profile, seed, angular_velocity) where {T}
    profile isa Tuple{Real,Real} ||
        throw(ArgumentError("annular wall_temperature requires (inner, outer)"))
    temperatures =
        map(x -> _require_finite_positive_real("annular wall temperature", x, T), profile)
    rotation = if angular_velocity === nothing
        (zero(T), zero(T))
    else
        angular_velocity isa Tuple{Real,Real} ||
            throw(ArgumentError("annular wall_angular_velocity requires (inner, outer)"))
        map(value -> _tah_thermal_angular_velocity(T, value), angular_velocity)
    end
    return _TAHAnnulusThermal(temperatures, _tah_thermal_seed(seed), rotation)
end

function _tah_wall_anchor_normal(mesh::ToroidalAnnulusGrid, point::_TAHDriftPoint, face::Int)
    Q = _exact_rational
    x, y, z = point
    kappa = Q(mesh.elongation)
    radius = Q(face == 1 ? mesh.r_inner : mesh.r_outer)
    relative_z = z - _tah_vertical_center(mesh, radius)
    lateral = relative_z / kappa
    R_center = _tah_section_center_at_height(mesh, radius, lateral)
    major2 = x^2 + y^2
    # The analytic wall equation supplies the exact positive major radius.
    R_center > 0 || throw(ArgumentError("annular anchor has a nonpositive section center"))
    R = (major2 + lateral^2 + R_center^2 - radius^2) / (2 * R_center)
    R > 0 && R^2 == major2 || throw(ArgumentError("annular anchor differs from its physical wall"))
    side = face == 1 ? 1 : -1
    radial = side * (R - R_center) / R
    normal_z = side * relative_z / kappa^2
    if _tah_triangular(mesh)
        normal_z *= 1 - 2Q(mesh.triangularity) * (R - R_center) / radius
    end
    normal = (radial * x, radial * y, normal_z)
    norm2 = sum(abs2, normal)
    norm2 > 0 || throw(ArgumentError("annular wall anchor normal is singular"))
    return normal, norm2, R
end

function _tah_thermal_frame(mesh::ToroidalAnnulusGrid, point::_TAHDriftPoint, face::Int)
    normal, norm2, R = _tah_wall_anchor_normal(mesh, point, face)
    x, y, _ = point
    toroidal = (-y / R, x / R, zero(_CompositeQ))
    tangent = _tah_cross(toroidal, normal)
    return normal, toroidal, tangent, norm2
end

function _tah_thermal_lanes(
    temperature::T,
    wall_seed::UInt64,
    flight,
    face::Int,
    ordinal::Int,
) where {T}
    Q = _exact_rational
    seed = _combine_seed(wall_seed, 0x7461685f74686572)
    for key in (
        UInt64(flight.step),
        UInt64(flight.population),
        UInt64(flight.marker),
        flight.id,
        UInt64(ordinal),
        UInt64(face),
    )
        seed = _combine_seed(seed, key)
    end
    rng = Random.Xoshiro(seed)
    variance = Q(temperature) / flight.mass
    # Match the open 52-bit midpoint convention of the planar thermal source.
    u = (Float64(rand(rng, UInt64) >> 12) + 0.5) * 0x1p-52
    flux_square = Q(-2 * log(u))
    units = (Random.randn(rng, Float64), Random.randn(rng, Float64))
    normal = _sqrt_from_exact(T, variance * flux_square)
    tangent = map(units) do x
        _sqrt_from_exact(T, variance * Q(x)^2, Int128(0), RoundNearest, signbit(x))
    end
    isfinite(normal) && _stored_positive(normal) && all(isfinite, tangent) ||
        throw(ArgumentError("annular thermal local sample is outside its materialized range"))
    ideal = variance * (flux_square + sum(x -> Q(x)^2, units)) / 2
    return Q(normal), map(Q, tangent), ideal
end

# The sign of a + b/sqrt(norm2) needs a square comparison only for opposed signs.
function _tah_thermal_component_sign(a, b, norm2)
    x, y = cmp(a, 0), cmp(b, 0)
    iszero(x) && return y
    (iszero(y) || x == y) && return x
    return x * cmp(a^2 * norm2, b^2)
end

function _tah_thermal_round(::Type{T}, a, b, norm2) where {T}
    iszero(b) && return _tah_round(T, a, "annular thermal Cartesian velocity")
    Q = _exact_rational
    sign = _tah_thermal_component_sign(a, b, norm2)
    iszero(sign) && return zero(T)
    compare(n, e) =
        _tah_thermal_component_sign(sign * a - _exact_binary_scale(Q(n), Int(e)), sign * b, norm2)
    return _tah_round_wall_velocity(T, compare, sign < 0, "annular thermal Cartesian velocity")
end

function _tah_drift_contact(
    mesh::ToroidalAnnulusGrid{T},
    p::_TAHDriftPoint,
    v::_TAHDriftPoint,
    _h::_CompositeQ,
    result,
    budget::_TAHDriftPoint,
    law::_TAHThermalFlight{T},
    ordinal::Int,
) where {T}
    face = first(result).face
    return _tah_thermal_contact(
        mesh,
        p,
        v,
        result,
        budget,
        law,
        law.wall.temperature[face],
        law.wall.seed,
        law.wall.angular_velocity[face],
        ordinal,
    )
end

function _tah_thermal_contact(
    mesh::ToroidalAnnulusGrid{T},
    p::_TAHDriftPoint,
    v::_TAHDriftPoint,
    result,
    budget::_TAHDriftPoint,
    flight,
    temperature::T,
    seed::UInt64,
    omega::T,
    ordinal::Int,
) where {T}
    Q = _exact_rational
    contact, polynomial = result
    root = _TAHSpecularRoot(polynomial, contact.outward_sign, contact.exact_time)
    radius = contact.face == 1 ? mesh.r_inner : mesh.r_outer
    normal_at_root = _tah_specular_normal(mesh, p, v, radius)
    root.outward * _tah_specular_sign(root, _tah_specular_polynomial_dot(normal_at_root, v)) > 0 ||
        throw(
            ArgumentError("annular thermal contact requires a strictly outward incident velocity"),
        )
    anchor = _tah_drift_anchor(mesh, p, v, nothing, root, contact.face, budget)
    normal, toroidal, tangent, norm2 = _tah_thermal_frame(mesh, anchor.point, contact.face)
    vn, (vphi, vpol), ideal = _tah_thermal_lanes(temperature, seed, flight, contact.face, ordinal)
    wall_velocity = if _particle_stored_zero(omega)
        nothing
    else
        x, y, _ = anchor.point
        (-Q(omega) * y, Q(omega) * x, zero(_CompositeQ))
    end
    outgoing = ntuple(3) do d
        azimuthal = vphi * toroidal[d]
        if wall_velocity !== nothing
            azimuthal += wall_velocity[d]
        end
        _tah_thermal_round(T, azimuthal, vn * normal[d] + vpol * tangent[d], norm2)
    end
    stored = map(Q, outgoing)
    _tah_dot(normal, v) < 0 && _tah_dot(normal, stored) > 0 ||
        throw(ArgumentError("annular thermal stored velocity does not enter its physical anchor"))
    # The outgoing sign check may narrow its own root. Preserve the flight's
    # actual lower-bound time and enclosure in the already admitted receipt.
    direction = _TAHSpecularRoot(root.polynomial, root.outward, root.bracket)
    outward_sign =
        _tah_specular_sign(direction, _tah_specular_polynomial_dot(normal_at_root, stored))
    direction.outward * outward_sign < 0 || throw(
        ArgumentError("annular thermal stored velocity does not enter at the algebraic contact"),
    )
    relative_in, relative_out = if wall_velocity === nothing
        v, stored
    else
        map(-, v, wall_velocity), map(-, stored, wall_velocity)
    end
    heat = ideal - sum(abs2, relative_in) / 2
    rounding = sum(abs2, relative_out) / 2 - ideal
    return (; anchor, root, outgoing, stored, impulse = map(-, v, stored), rounding, heat)
end
