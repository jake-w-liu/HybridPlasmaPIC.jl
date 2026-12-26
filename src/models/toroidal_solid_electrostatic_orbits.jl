# The facets n_R*R + n_Z*Z <= bound of the wall, exactly and as certified numbers.
struct _TSEWalls <: AbstractVector{NTuple{3,_CompositeQ}}
    exact::Vector{NTuple{3,_CompositeQ}}
    certified::Vector{NTuple{3,_BoundedDouble}}

    function _TSEWalls(exact::Vector{NTuple{3,_CompositeQ}})
        return new(exact, map(wall -> map(_bounded, wall), exact))
    end
end
Base.size(walls::_TSEWalls) = size(walls.exact)
Base.getindex(walls::_TSEWalls, i::Int) = walls.exact[i]

function _tse_polygon_walls(mesh)
    Q = _exact_rational
    exact = map(1:mesh.poloidal_cells) do i
        j = mod1(i + 1, mesh.poloidal_cells)
        a, b = mesh._meridian[mesh.free+i], mesh._meridian[mesh.free+j]
        normal = (b[2] - a[2], a[1] - b[1])
        (normal..., _tsm_dot(normal, a) + normal[1] * Q(mesh.R0))
    end
    return _TSEWalls(exact)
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

# Whether a flight certainly stays strictly inside of every facet. The square root of D is a
# convex function of time. For an outward radial coefficient both ends therefore suffice. For an
# inward one |n_R|*sqrt(D) > |b0+b1*t| is sufficient, and the parabola of the squares shows it.
function _tse_certainly_inside(walls::_TSEWalls, D, z, vz, h)
    inside, two = _bounded_positive, _bounded(2.0)
    return all(walls.certified) do (nr, nz, bound)
        b0, b1 = bound - nz * z, -(nz * vz)
        ending = b0 + h * b1
        ahead = inside(b0) && inside(ending)
        _bounded_exact_zero(nr) && return ahead
        nr.value[1] < 0 && ahead && return true
        # The margin (b0+b1*t)^2 - n_R^2*D, or its negative for an inward radial coefficient.
        square = nr * nr
        a, b, c = b0 * b0 - square * D[1], two * b0 * b1 - square * D[2], b1 * b1 - square * D[3]
        nr.value[1] > 0 && return ahead && inside(a) && inside(a + h * (b + h * c))
        a, b, c = -a, -b, -c
        slope = b + two * h * c
        return inside(a) &&
               inside(a + h * (b + h * c)) &&
               (inside(b) || inside(-slope) || inside(two * two * a * c - b * b))
    end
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
    return _tse_turn_by(turn, _from_exact(Float64, y / scale), _from_exact(Float64, x / scale))
end

function _tse_turn_by(turn::T, sine, cosine) where {T}
    delta = atan(sine, cosine) / (2pi)
    wrapped = _round_once(T, _boris_accuracy_mode()) do number
        _formula_mod(number, number(turn) + number(delta), number(1.0))
    end
    return isone(wrapped) ? zero(T) : wrapped
end

# A flight without contact from certified numbers, or nothing where the exact ones must decide.
# After a contact it starts at a rational point.
function _tse_certified_drift(mesh::ToroidalSolidGrid{T}, walls, point, vr, vz, ell, h) where {T}
    number = _BoundedNumber()
    axis, z, radial, axial = map(number, (mesh.R0, point[2], vr, vz))
    time, major = number(h), axis + number(point[1])
    azimuthal = number(ell) / major
    D = (major * major, number(2.0) * major * radial, radial * radial + azimuthal * azimuthal)
    _tse_certainly_inside(walls, D, z, axial, time) || return nothing
    x, y = major + time * radial, time * azimuthal
    next_major = _bounded_sqrt(x * x + y * y)
    projected = (x * radial + y * azimuthal) / next_major
    rounded = map(a -> _bounded_round(T, a), (next_major - axis, z + time * axial, projected))
    all(((value, certain),) -> certain && isfinite(value), rounded) || return nothing
    next_xi, next_z, next_vr = map(first, rounded)
    _bounded_exact_zero(y) && _bounded_positive(x) && return (next_xi, next_z, point[3]), next_vr
    size_x, size_y = abs(x), abs(y)
    scale = if _bounded_positive(size_x - size_y)
        size_x
    elseif _bounded_positive(size_y - size_x)
        size_y
    else
        return nothing
    end
    (sine, certain_sine), (cosine, certain_cosine) =
        map(a -> _bounded_round(Float64, a / scale), (y, x))
    certain_sine && certain_cosine || return nothing
    return (next_xi, next_z, _tse_turn_by(point[3], sine, cosine)), next_vr
end

function _tse_free_drift(mesh, walls, point, vr, vz, ell, h)
    path = (mesh, walls, point, vr, vz, ell, h)
    certified = _boris_accuracy_mode() ? _tse_certified_drift(path...) : nothing
    flight = certified === nothing ? _tse_exact_drift(path...) : certified
    (xi, z, _), _ = flight
    _tsm_locate_index(mesh, map(_exact_rational, (xi, z)))
    return flight
end

function _tse_exact_drift(mesh::ToroidalSolidGrid{T}, walls, point, vr, vz, ell, h) where {T}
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
    prepare(gradient) = map(_PreparedRational, gradient)
    return (; gradients = map(prepare, gradients), axis = prepare(axis))
end

function _tse_gather_gradient(mesh, field, point)
    all(iszero, point) && return field.axis
    index, _ = _tsm_locate_index(mesh, point)
    return field.gradients[index]
end
