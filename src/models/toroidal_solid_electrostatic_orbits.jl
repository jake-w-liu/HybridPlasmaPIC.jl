function _tse_polygon_walls(mesh)
    Q = _exact_rational
    return map(1:mesh.poloidal_cells) do i
        j = mod1(i + 1, mesh.poloidal_cells)
        a, b = mesh._meridian[mesh.free+i], mesh._meridian[mesh.free+j]
        normal = (b[2] - a[2], a[1] - b[1])
        (normal..., _tsm_dot(normal, a) + normal[1] * Q(mesh.R0))
    end
end

@inline _tse_quadratic_value(a, b, c, t) = a + t * (b + t * c)

function _tse_nonnegative_quadratic(a, b, c, lo, hi)
    _tse_quadratic_value(a, b, c, lo) >= 0 && _tse_quadratic_value(a, b, c, hi) >= 0 || return false
    if c > 0 && b + 2c * lo < 0 < b + 2c * hi
        return 4a * c >= b^2
    end
    return true
end

# Each facet is n_R*sqrt(D(t)) <= b0+b1*t. For an inward radial
# coefficient only the subinterval with negative affine RHS needs squaring.
function _tse_admitted_flight(walls, D, z, vz, h)
    zero_time = zero(_CompositeQ)
    for (nr, nz, bound) in walls
        b0, b1 = bound - nz * z, -nz * vz
        end_bound = b0 + h * b1
        if iszero(nr)
            min(b0, end_bound) >= 0 || return false
            continue
        end
        a, b, c = map(-, (b0^2, 2b0 * b1, b1^2), map(value -> nr^2 * value, D))
        if nr > 0
            min(b0, end_bound) >= 0 && _tse_nonnegative_quadratic(a, b, c, zero_time, h) ||
                return false
        elseif min(b0, end_bound) < 0
            lo = b0 <= 0 ? zero_time : -b0 / b1
            hi = end_bound <= 0 ? h : -b0 / b1
            _tse_nonnegative_quadratic(-a, -b, -c, lo, hi) || return false
        end
    end
    return true
end

function _tse_round_radius(::Type{T}, major2, axis) where {T}
    # Round sqrt(D) - R0 before either large operand is rounded.
    compare(n, e) = _inverse_root_sum_sign(
        -axis - _exact_binary_scale(_exact_rational(n), Int(e)),
        major2,
        major2,
    )
    sign = cmp(major2, axis^2)
    iszero(sign) && return zero(T)
    if sign < 0
        negative_compare(n, e) = _inverse_root_sum_sign(
            axis - _exact_binary_scale(_exact_rational(n), Int(e)),
            -major2,
            major2,
        )
        return _round_finite_component(T, negative_compare, true, "solid toroidal drift radius")
    end
    return _round_finite_component(T, compare, false, "solid toroidal drift radius")
end

function _tse_drift_turn(::Type{T}, turn, x, y) where {T}
    iszero(y) && x > 0 && return turn
    Q = _exact_rational
    scale = max(abs(x), abs(y))
    delta = atan(_from_exact(Float64, y / scale), _from_exact(Float64, x / scale)) / (2pi)
    wrapped = _tah_round(T, mod(Q(turn) + Q(delta), one(_CompositeQ)), "solid toroidal drift turn")
    return isone(wrapped) ? zero(T) : wrapped
end

function _tse_free_drift(mesh::ToroidalSolidGrid{T}, walls, point, vr, vz, ell, h) where {T}
    Q = _exact_rational
    xi, z, turn = point
    axis, z0 = Q(mesh.R0), Q(z)
    major = axis + Q(xi)
    radial, axial, azimuthal = Q(vr), Q(vz), ell / major
    D = (major^2, 2major * radial, radial^2 + azimuthal^2)
    _tse_admitted_flight(walls, D, z0, axial, h) ||
        throw(ArgumentError("solid toroidal flight exits the grounded polygon"))
    x, y = major + h * radial, h * azimuthal
    major2 = x^2 + y^2
    major2 > 0 || throw(ArgumentError("solid toroidal flight reaches a nonpositive major radius"))
    next_xi = _tse_round_radius(T, major2, axis)
    next_z = _tah_round(T, z0 + h * axial, "solid toroidal drift height")
    _tsm_locate_index(mesh, (Q(next_xi), Q(next_z)))
    projected = x * radial + y * azimuthal
    next_vr = _sqrt_from_exact(T, projected^2 / major2, Int128(0), RoundNearest, projected < 0)
    isfinite(next_vr) || throw(ArgumentError("solid toroidal drift radial velocity is not finite"))
    return (next_xi, next_z, _tse_drift_turn(T, turn, x, y)), next_vr
end

function _tse_gradient(mesh, potential)
    Q = _exact_rational
    gradients = map(mesh._elements) do element
        values = map(i -> Q(potential[i]), element.nodes)
        ntuple(d -> sum(i -> values[i] * element.gradient[i][d], 1:3), Val(2))
    end
    # At the axis each incident P1 element has a finite one-sided gradient.
    # Recover their common linear part with represented physical-volume weights.
    fan = _tsm_axis_elements(mesh)
    volume = sum(i -> mesh._elements[i].volume, fan)
    axis = ntuple(d -> sum(i -> mesh._elements[i].volume * gradients[i][d], fan) / volume, Val(2))
    return (; gradients, axis)
end

function _tse_gather_gradient(mesh, field, point)
    all(iszero, point) && return field.axis
    index, _ = _tsm_locate_index(mesh, point)
    return field.gradients[index]
end
