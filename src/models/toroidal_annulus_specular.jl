mutable struct _TAHSpecularRoot
    polynomial::Vector{_CompositeQ}
    outward::Int
    bracket::NTuple{2,_CompositeQ}
end

function _tah_specular_polynomial_product(a, b)
    (isempty(a) || isempty(b)) && return _CompositeQ[]
    result = zeros(_CompositeQ, length(a) + length(b) - 1)
    for j in eachindex(a), k in eachindex(b)
        result[j+k-1] += a[j] * b[k]
    end
    return _tah_contact_trim!(result)
end

function _tah_specular_polynomial_add(a, scale, b)
    result = zeros(_CompositeQ, max(length(a), length(b)))
    for j in eachindex(a)
        result[j] = a[j]
    end
    for j in eachindex(b)
        result[j] += scale * b[j]
    end
    return _tah_contact_trim!(result)
end

function _tah_specular_polynomial_dot(polynomials, coefficients)
    result = _CompositeQ[]
    for (poly, coefficient) in zip(polynomials, coefficients)
        result = _tah_specular_polynomial_add(result, coefficient, poly)
    end
    return result
end

function _tah_specular_gcd(a, b)
    while !isempty(b)
        a, b = b, _tah_contact_remainder(a, b)
    end
    return a
end

# Determine the sign at the identified real root without replacing it by a
# floating point. A gcd detects equality before interval refinement, so a
# shared algebraic root (including an exact rounding tie) terminates.
function _tah_specular_sign(root, polynomial)
    lo, hi = root.bracket
    lo == hi && return cmp(_tah_contact_eval(polynomial, lo), 0)
    poly = _tah_contact_remainder(polynomial, root.polynomial)
    isempty(poly) && return 0
    length(poly) == 1 && return cmp(only(poly), 0)
    sturm = _tah_contact_sturm(poly)
    if _tah_contact_root_count(sturm, lo, hi) != 0
        common = _tah_specular_gcd(root.polynomial, poly)
        if length(common) > 1 && _tah_contact_root_count(_tah_contact_sturm(common), lo, hi) != 0
            return 0
        end
        while _tah_contact_root_count(sturm, lo, hi) != 0
            root.bracket = _tah_contact_refine(root.polynomial, root.outward, (lo, hi))
            lo, hi = root.bracket
            lo == hi && return cmp(_tah_contact_eval(poly, lo), 0)
        end
    end
    return _tah_contact_side(poly, lo, 1)
end

function _tah_specular_normal(mesh, point, velocity, radius)
    Q = _exact_rational
    if _tah_triangular(mesh)
        terms = _tah_triangular_contact_terms(mesh, point, velocity, radius)
        base, center = terms.base, terms.center
        meridian = _tah_specular_polynomial_add(base, -2, terms.center2)
        # At the physical root base=2*C*R, so base*(R-C)=C*(2*R^2-base).
        radial = _tah_specular_polynomial_product(
            center, _tah_specular_polynomial_add(map(x -> 2x, terms.major2), -1, base),
        )
        vertical_factor = _tah_specular_polynomial_add(
            base, -2Q(mesh.triangularity) / Q(radius), radial,
        )
        lateral = map(y -> y / Q(mesh.elongation), terms.lateral)
        return (
            _tah_specular_polynomial_product(meridian, _CompositeQ[point[1], velocity[1]]),
            _tah_specular_polynomial_product(meridian, _CompositeQ[point[2], velocity[2]]),
            _tah_specular_polynomial_product(vertical_factor, lateral),
        )
    end
    (a, b, c), _ = _tah_contact_terms(mesh, point, velocity, radius)
    major = _CompositeQ[a, b, c]
    center = _tah_radial_center(mesh, radius)
    meridian = _CompositeQ[a-2*center^2, b, c]
    vertical_scale = inv(Q(mesh.elongation)^2)
    # At contact A=2R_center*sqrt(X²+Y²). The polynomial vector is the physical
    # radial gradient divided by 2 and scaled by A, which is strictly positive.
    return ntuple(3) do d
        factor = d == 3 ? major : meridian
        scale = d == 3 ? vertical_scale : one(_CompositeQ)
        position = d == 3 ? point[d] - _tah_vertical_center(mesh, radius) : point[d]
        _tah_specular_polynomial_product(factor, _CompositeQ[scale*position, scale*velocity[d]])
    end
end

function _tah_specular_round(::Type{T}, root, numerator, denominator) where {T}
    lo, hi = root.bracket
    if lo == hi
        value = _tah_contact_eval(numerator, lo) / _tah_contact_eval(denominator, lo)
        return _tah_round(T, value, "annular specular velocity")
    end
    sign = _tah_specular_sign(root, numerator)
    iszero(sign) && return zero(T)
    magnitude = sign < 0 ? map(-, numerator) : numerator
    function compare(n, e)
        target = _exact_binary_scale(_exact_rational(n), Int(e))
        return _tah_specular_sign(
            root,
            _tah_specular_polynomial_add(magnitude, -target, denominator),
        )
    end
    return _tah_round_wall_velocity(T, compare, sign < 0, "annular specular velocity")
end

function _tah_round_wall_velocity(::Type{T}, compare, negative, context) where {T}
    lower = Int128(exponent(nextfloat(zero(T)))) - 2
    # The component is bounded by the Euclidean norm of three finite stores.
    upper = Int128(exponent(floatmax(T))) + 2
    while upper - lower > 1
        mid = (lower + upper) >> 1
        if compare(BigInt(1), mid) >= 0
            lower = mid
        else
            upper = mid
        end
    end
    result = _round_exact_comparison(T, lower, compare, negative)
    isfinite(result) || throw(ArgumentError("$context is outside its materialized range"))
    return result
end

function _tah_specular_at_contact(
    mesh::ToroidalAnnulusGrid{T},
    p::NTuple{3,_CompositeQ},
    v::NTuple{3,_CompositeQ},
    h::_CompositeQ,
    contact,
    polynomial,
) where {T}
    root = _TAHSpecularRoot(polynomial, contact.outward_sign, contact.exact_time)
    radius = contact.face == 1 ? mesh.r_inner : mesh.r_outer
    normal = _tah_specular_normal(mesh, p, v, radius)
    projection = _tah_specular_polynomial_dot(normal, v)
    root.outward * _tah_specular_sign(root, projection) > 0 || throw(
        ArgumentError("annular specular contact requires a strictly outward incident velocity"),
    )
    squares = map(n -> _tah_specular_polynomial_product(n, n), normal)
    norm2 =
        _tah_contact_remainder(_tah_specular_polynomial_dot(squares, (1, 1, 1)), root.polynomial)
    _tah_specular_sign(root, norm2) > 0 ||
        throw(ArgumentError("annular specular contact has a singular physical normal"))
    outgoing = ntuple(3) do d
        reflected = _tah_specular_polynomial_product(projection, normal[d])
        # Form v_d*|n|² - 2(v·n)n_d before exact contact comparison.
        parallel = map(x -> v[d] * x, norm2)
        numerator = _tah_specular_polynomial_add(parallel, -2, reflected)
        _tah_specular_round(T, root, _tah_contact_remainder(numerator, root.polynomial), norm2)
    end
    stored = map(_exact_rational, outgoing)
    root.outward * _tah_specular_sign(root, _tah_specular_polynomial_dot(normal, stored)) < 0 ||
        throw(
            ArgumentError(
                "annular specular outgoing velocity is not strictly inward at stored precision",
            ),
        )
    impulse = map(-, stored, v)
    rounding = (sum(abs2, stored) - sum(abs2, v)) / 2
    lo, hi = contact.exact_time
    receipt = (;
        contact,
        outgoing_velocity = outgoing,
        remaining_time = (h - hi, h - lo),
        specific_ion_impulse = impulse,
        specific_wall_impulse = map(-, impulse),
        specific_wall_heat = zero(_CompositeQ),
        specific_velocity_rounding_work = rounding,
    )
    return receipt, root
end

"""
    toroidal_annulus_specular_contact(mesh, point, velocity, duration)

Find the first outward Cartesian contact and reflect off the stationary wall's
physical normal. Return `nothing` if there is no outward contact. Otherwise
return the contact, nearest stored outgoing velocity, exact represented
specific impulses and kinetic rounding, and the remaining flight interval.
An outward grazing event or an outgoing velocity that fails strict inward
orientation is rejected. The remaining flight is left to the caller.
"""
function toroidal_annulus_specular_contact(
    mesh::ToroidalAnnulusGrid{T},
    point::NTuple{3,Real},
    velocity::NTuple{3,Real},
    duration::Real,
) where {T}
    p, v, h = _tah_cartesian_flight(mesh, point, velocity, duration)
    result = _tah_annular_contact(mesh, p, v, h)
    result === nothing && return nothing
    receipt, _ = _tah_specular_at_contact(mesh, p, v, h, result...)
    return receipt
end

include("toroidal_annulus_specular_drift.jl")
