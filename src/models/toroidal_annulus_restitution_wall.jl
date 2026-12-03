struct _TAHAnnulusRestitution{T}
    coefficient::NTuple{2,T}
end

function _tah_restitution_coefficient(::Type{T}, value) where {T}
    value isa Real && isfinite(value) && _stored_positive(value) && value <= 1 ||
        throw(ArgumentError("annular restitution coefficients must lie in (0, 1]"))
    stored = _require_finite_positive_real("annular wall restitution", value, T)
    (isone(value) || !isone(stored)) || throw(
        ArgumentError("annular restitution loses its nonunit value at mesh precision"),
    )
    return stored
end

function _tah_restitution_wall(::Type{T}, profile) where {T}
    profile isa Tuple{Real,Real} ||
        throw(ArgumentError("annular wall_restitution requires (inner, outer)"))
    return _TAHAnnulusRestitution{T}(map(value -> _tah_restitution_coefficient(T, value), profile))
end

# The stationary heat-bearing event shape is shared with diffuse walls.
_tah_drift_events(::Type{T}, ::_TAHAnnulusRestitution{T}) where {T} = _TAHThermalDriftEvent{T}[]
_tah_drift_event(event, heat, ::_TAHAnnulusRestitution) = _TAHThermalDriftEvent(event, heat)

function _tah_drift_contact(
    mesh::ToroidalAnnulusGrid{T},
    p::_TAHDriftPoint,
    v::_TAHDriftPoint,
    h::_CompositeQ,
    result,
    budget::_TAHDriftPoint,
    law::_TAHAnnulusRestitution{T},
    ordinal::Int,
) where {T}
    return _tah_restitution_contact(
        mesh,
        p,
        v,
        h,
        result,
        budget,
        law.coefficient[first(result).face],
        ordinal,
    )
end

function _tah_restitution_contact(
    mesh::ToroidalAnnulusGrid{T},
    p::_TAHDriftPoint,
    v::_TAHDriftPoint,
    h::_CompositeQ,
    result,
    budget::_TAHDriftPoint,
    coefficient::T,
    ordinal::Int,
) where {T}
    contact, polynomial = result
    if isone(coefficient)
        return _tah_drift_contact(mesh, p, v, h, result, budget, nothing, ordinal)
    end

    root = _TAHSpecularRoot(polynomial, contact.outward_sign, contact.exact_time)
    radius = contact.face == 1 ? mesh.r_inner : mesh.r_outer
    normal_at_root = _tah_specular_normal(mesh, p, v, radius)
    root.outward * _tah_specular_sign(root, _tah_specular_polynomial_dot(normal_at_root, v)) > 0 ||
        throw(ArgumentError("annular restitution requires a strictly outward incident velocity"))

    anchor = _tah_drift_anchor(mesh, p, v, nothing, root, contact.face, budget)
    normal, norm2, _ = _tah_wall_anchor_normal(mesh, anchor.point, contact.face)
    projection = _tah_dot(normal, v)
    projection < 0 || throw(ArgumentError("annular restitution incidence does not enter the wall"))
    e = _exact_rational(coefficient)
    scale = (1 + e) * projection / norm2
    ideal = map((u, n) -> u - scale * n, v, normal)
    outgoing = map(u -> _tah_round(T, u, "annular restitution velocity"), ideal)
    stored = map(_exact_rational, outgoing)
    _tah_dot(normal, stored) > 0 ||
        throw(ArgumentError("annular restitution stored velocity does not enter the anchor"))
    # Test the stored release at the true crossing without changing the actual
    # lower-bound flight time and the recorded enclosure used for the anchor.
    direction = _TAHSpecularRoot(root.polynomial, root.outward, root.bracket)
    outward_sign =
        _tah_specular_sign(direction, _tah_specular_polynomial_dot(normal_at_root, stored))
    direction.outward * outward_sign < 0 ||
        throw(ArgumentError("annular restitution stored velocity does not enter at the crossing"))

    # At the represented physical wall, the exact normal projection changes
    # by -e and tangential energy is unchanged. The stationary wall receives
    # -heat. Rounding is the remaining stored kinetic change.
    heat = -(1 - e^2) * projection^2 / (2 * norm2)
    rounding = (sum(abs2, stored) - sum(abs2, v)) / 2 - heat
    return (; anchor, root, outgoing, stored, impulse = map(-, v, stored), rounding, heat)
end
