# Powers are in ascending order throughout this file.
function _tah_contact_terms(mesh, point, velocity, radius)
    Q = _exact_rational
    x, y, z = point
    u, v, w = velocity
    kappa = Q(mesh.elongation)
    z = _tah_centered_vertical(mesh, z, radius)
    w /= kappa
    major2 = (x^2 + y^2, 2 * (x * u + y * v), u^2 + v^2)
    center = _tah_radial_center(mesh, radius)
    a = major2[1] + z^2 + center^2 - Q(radius)^2
    b = major2[2] + 2 * z * w
    c = major2[3] + w^2
    return (a, b, c), major2
end

function _tah_triangular_section_path(mesh, z, w, radius)
    Q = _exact_rational
    a = _tah_centered_vertical(mesh, z, radius)
    b = w / Q(mesh.elongation)
    slope = Q(mesh.triangularity) / Q(radius)
    center = (_tah_radial_center(mesh, radius) + slope * a^2, 2slope * a * b, slope * b^2)
    return (a, b), center
end

function _tah_triangular_contact_terms(mesh, point, velocity, radius)
    Q = _exact_rational
    x, y, z = point
    u, v, w = velocity
    height, shift = _tah_triangular_section_path(mesh, z, w, radius)
    lateral = collect(height)
    center = _tah_contact_trim!(collect(shift))
    lateral2 = _tah_specular_polynomial_product(lateral, lateral)
    major2 = _CompositeQ[x^2+y^2, 2*(x*u+y*v), u^2+v^2]
    center2 = _tah_specular_polynomial_product(center, center)
    base = _tah_specular_polynomial_add(_CompositeQ[-Q(radius)^2], 1, major2)
    base = _tah_specular_polynomial_add(base, 1, lateral2)
    base = _tah_specular_polynomial_add(base, 1, center2)
    return (; base, center, center2, major2, lateral)
end

# Only the sign, roots and remainders modulo the contact polynomial are used.
# Put X, Y, lateral height, center and radius over one positive denominator s.
# The coefficients below then represent s^4 P, exactly, with no intermediate
# rational reductions. Remove their common content before any Sturm divisions.
function _tah_triangular_contact_polynomial(mesh, point, velocity, radius)
    height, shift = _tah_triangular_section_path(mesh, point[3], velocity[3], radius)
    x, y, u, v, z, w, a, b, c, r = _tah_contact_integers((
        point[1],
        point[2],
        velocity[1],
        velocity[2],
        height...,
        shift...,
        _exact_rational(radius),
    ))
    major2 = (x^2 + y^2, 2 * (x * u + y * v), u^2 + v^2)
    center2 = (a^2, 2a * b, b^2 + 2a * c, 2b * c, c^2)
    base = (
        major2[1] + z^2 + center2[1] - r^2,
        major2[2] + 2z * w + center2[2],
        major2[3] + w^2 + center2[3],
        center2[4],
        center2[5],
    )
    coefficients = zeros(BigInt, 9) # square of a quartic, in ascending powers
    for j in eachindex(base)
        coefficients[2j-1] += base[j]^2
        for k = 1:(j-1)
            coefficients[j+k-1] += 2 * base[j] * base[k]
        end
        for k in eachindex(major2)
            coefficients[j+k-1] -= 4 * center2[j] * major2[k]
        end
    end
    _tah_contact_trim!(coefficients)
    isempty(coefficients) && return _CompositeQ[]
    content = abs(reduce(gcd, coefficients)) # A constant can have either sign.
    return _CompositeQ[div(value, content) for value in coefficients]
end

function _tah_contact_polynomial(mesh, point, velocity, radius)
    if _tah_triangular(mesh)
        # P = F*((R+C)^2 + lateral^2 - r^2), where F is the physical
        # radial level. If |lateral| ≤ r, inboard clearance proves
        # C > sqrt(r^2-lateral^2). Outside that band the second factor
        # is positive from lateral^2-r^2 alone.
        return _tah_triangular_contact_polynomial(mesh, point, velocity, radius)
    end
    (a, b, c), major2 = _tah_contact_terms(mesh, point, velocity, radius)
    scale = 4 * _tah_radial_center(mesh, radius)^2
    return _tah_contact_trim!(
        _CompositeQ[a^2-scale*major2[1], 2a*b-scale*major2[2], b^2+2a*c-scale*major2[3], 2b*c, c^2],
    )
end

function _tah_contact_trim!(poly)
    while !isempty(poly) && iszero(last(poly))
        pop!(poly)
    end
    return poly
end

function _tah_contact_eval(poly, t)
    iszero(t) && !isempty(poly) && return _CompositeQ(first(poly))
    value = zero(_CompositeQ)
    for i in reverse(eachindex(poly))
        value = value * t + poly[i]
    end
    return value
end

# Bisection needs only signs. Clear the positive common denominator once so each
# subsequent Horner evaluation uses integer products without fraction reductions.
function _tah_contact_integers(poly)
    all(isinteger, poly) && return BigInt[numerator(a) for a in poly]
    scale = one(BigInt)
    for coefficient in poly
        scale = lcm(scale, denominator(coefficient))
    end
    return BigInt[numerator(a) * div(scale, denominator(a)) for a in poly]
end

_tah_contact_sign(poly, t) = cmp(_tah_contact_eval(poly, t), 0)

# The coefficients can share storage with the original polynomial.
# Only the three private integers belong to this bisection.
function _tah_contact_sign!(scratch, coefficients::Vector{BigInt}, t::_CompositeQ)
    value, power, term = scratch
    mpz = Base.GMP.MPZ
    mpz.set!(value, last(coefficients))
    mpz.set_ui!(power, 1)
    for i = (length(coefficients)-1):-1:1
        mpz.mul!(power, denominator(t))
        mpz.mul!(value, numerator(t))
        mpz.mul!(term, coefficients[i], power)
        mpz.add!(value, term)
    end
    return iszero(value) ? 0 : (value < 0 ? -1 : 1)
end

# For h = a/b, t = h*u/(1+u) maps u > 0 onto the open flight. Up to a positive factor,
# b^n (1+u)^n P(t) has terms c[i] a^i b^(n-i) u^i (1+u)^(n-i). Pascal additions expand
# the last power. Descartes' rule determines the count exactly for zero or one sign
# change. More changes can include pairs of complex roots or tangencies, so use Sturm.
function _tah_contact_root_bound(poly, h)
    terms = _tah_contact_integers(poly)
    a, b = numerator(h), denominator(h)
    n = length(terms) - 1
    for i = 0:n
        terms[i+1] *= a^i * b^(n - i)
    end
    for high = n:-1:1, i = 1:high
        terms[i+1] += terms[i]
    end
    previous, changes = 0, 0
    for term in terms
        iszero(term) && continue
        side = term < 0 ? -1 : 1
        changes += previous * side < 0
        previous = side
    end
    return changes
end

_tah_contact_derivative(poly) = _CompositeQ[(i - 1) * poly[i] for i = 2:length(poly)]

function _tah_contact_remainder(dividend, divisor)
    remainder = copy(dividend)
    while length(remainder) >= length(divisor)
        shift = length(remainder) - length(divisor)
        scale = last(remainder) / last(divisor)
        for j in eachindex(divisor)
            remainder[shift+j] -= scale * divisor[j]
        end
        _tah_contact_trim!(remainder)
    end
    return remainder
end

function _tah_contact_sturm(poly)
    chain = [poly, _tah_contact_derivative(poly)]
    while true
        remainder = _tah_contact_remainder(chain[end-1], chain[end])
        isempty(remainder) && return chain
        scale = abs(last(remainder))
        for j in eachindex(remainder)
            remainder[j] = -remainder[j] / scale
        end
        push!(chain, remainder)
    end
end

# Use the first nonzero Taylor coefficient at an interval endpoint. This is
# also defined when a repeated root makes several Sturm rows vanish together.
function _tah_contact_side(poly, t, direction)
    sense = 1
    while !isempty(poly)
        sign_at_t = cmp(_tah_contact_eval(poly, t), 0)
        iszero(sign_at_t) || return sense * sign_at_t
        poly = _tah_contact_derivative(poly)
        sense *= direction
    end
    return 0
end

function _tah_contact_variations(chain, t, direction)
    previous, changes = 0, 0
    for poly in chain
        side = _tah_contact_side(poly, t, direction)
        changes += (previous * side < 0)
        previous = side
    end
    return changes
end

_tah_contact_root_count(chain, lo, hi) =
    _tah_contact_variations(chain, lo, 1) - _tah_contact_variations(chain, hi, -1)

# An upper bound of |poly(t) - poly(0)| for 0 <= t <= duration.
function _tah_contact_change(poly, duration)
    change = zero(_CompositeQ)
    for i in reverse(2:length(poly))
        change = (change + abs(poly[i])) * duration
    end
    return change
end

function _tah_contact_first_exit(poly, outward, duration)
    length(poly) > 1 || return nothing
    # Most flights are too short to reach the wall. Their polynomial keeps its sign, and counting
    # its roots would take most of the time of a step.
    abs(first(poly)) > _tah_contact_change(poly, duration) && return nothing
    start = zero(_CompositeQ)
    if iszero(first(poly)) && _tah_contact_side(poly, start, 1) == outward
        return (start, start)
    end
    roots = _tah_contact_root_bound(poly, duration)
    if roots == 1
        _tah_exits(poly, outward, start, duration) && return (start, duration)
    elseif roots > 1
        bracket = _tah_first_open_exit(poly, outward, start, duration)
        bracket === nothing || return bracket
    end
    if iszero(_tah_contact_eval(poly, duration)) && _tah_exits(poly, outward, duration, duration)
        return (duration, duration)
    end
    return nothing
end

function _tah_exits(poly, outward, lo, hi)
    return _tah_contact_side(poly, lo, lo == hi ? -1 : 1) == -outward &&
           _tah_contact_side(poly, hi, lo == hi ? 1 : -1) == outward
end

# Only ambiguous intervals need the Sturm chain and a subdivision stack.
function _tah_first_open_exit(poly, outward, start, duration)
    chain = _tah_contact_sturm(poly)
    roots = _tah_contact_root_count(chain, start, duration)
    brackets = Tuple{_CompositeQ,_CompositeQ,Int}[(start, duration, roots)]
    while !isempty(brackets)
        lo, hi, roots = pop!(brackets)
        iszero(roots) && continue
        if roots == 1
            _tah_exits(poly, outward, lo, hi) && return (lo, hi)
            continue
        end
        mid = (lo + hi) / 2
        # The stack is processed in flight order. Split roots exactly at the
        # midpoint into their own singleton so neither open half owns them.
        push!(brackets, (mid, hi, _tah_contact_root_count(chain, mid, hi)))
        if iszero(_tah_contact_eval(poly, mid))
            push!(brackets, (mid, mid, 1))
        end
        push!(brackets, (lo, mid, _tah_contact_root_count(chain, lo, mid)))
    end
    return nothing
end

function _tah_contact_refine(poly, outward, bracket, split = sum(bracket) / 2)
    lo, hi = bracket
    lo == hi && return bracket
    side = _tah_contact_sign(poly, split)
    iszero(side) && return (split, split)
    return side == outward ? (lo, split) : (split, hi)
end

function _tah_contact_first_wall(inner_poly, inner, outer_poly, outer)
    inner === nothing && return (2, outer)
    outer === nothing && return (1, inner)
    while true
        inner[2] <= outer[1] && return (1, inner)
        outer[2] <= inner[1] && return (2, outer)
        inner = _tah_contact_refine(inner_poly, -1, inner)
        outer = _tah_contact_refine(outer_poly, 1, outer)
    end
end

function _tah_contact_machine_times(::Type{T}, bracket) where {T}
    Q = _exact_rational
    lo, hi = bracket
    a, b = _from_exact(T, lo), _from_exact(T, hi)
    return (Q(a) > lo ? prevfloat(a) : a, Q(b) < hi ? nextfloat(b) : b)
end

function _tah_contact_machine_bracket(::Type{T}, poly, outward, bracket) where {T}
    Q = _exact_rational
    lo, hi = bracket
    a, b = _tah_contact_machine_times(T, bracket)
    lo == hi && return bracket, (a, b)
    coefficients = _tah_contact_integers(poly)
    scratch = (BigInt(0), BigInt(0), BigInt(0))
    side(t) = _tah_contact_sign!(scratch, coefficients, t)
    while true
        if (a == b || nextfloat(a) == b) && !iszero(side(lo)) && !iszero(side(hi))
            return (lo, hi), (a, b)
        end
        mid = (lo + hi) / 2
        nearest = _from_exact(T, mid)
        pivot = Q(nearest)
        if mid != pivot && lo < pivot < hi && iszero(side(pivot))
            # A representable root need not be on the bisection mesh of h.
            return (pivot, pivot), (nearest, nearest)
        end
        # Update only the moving endpoint. The exact comparison with
        # its nearest float also gives both directed roundings at a root.
        sign_at_mid = side(mid)
        if iszero(sign_at_mid)
            lower = pivot > mid ? prevfloat(nearest) : nearest
            upper = pivot < mid ? nextfloat(nearest) : nearest
            return (mid, mid), (lower, upper)
        elseif sign_at_mid == outward
            hi = mid
            b = pivot < mid ? nextfloat(nearest) : nearest
        else
            lo = mid
            a = pivot > mid ? prevfloat(nearest) : nearest
        end
    end
end

function _tah_annular_contact(mesh::ToroidalAnnulusGrid{T}, point, velocity, duration) where {T}
    inner_poly = _tah_contact_polynomial(mesh, point, velocity, mesh.r_inner)
    outer_poly = _tah_contact_polynomial(mesh, point, velocity, mesh.r_outer)
    t0 = zero(_CompositeQ)
    _tah_contact_eval(inner_poly, t0) >= 0 && _tah_contact_eval(outer_poly, t0) <= 0 ||
        throw(ArgumentError("annular contact flight starts outside the closed annulus"))
    iszero(duration) && return nothing
    inner = _tah_contact_first_exit(inner_poly, -1, duration)
    outer = _tah_contact_first_exit(outer_poly, 1, duration)
    inner === nothing && outer === nothing && return nothing
    face, bracket = _tah_contact_first_wall(inner_poly, inner, outer_poly, outer)
    poly, outward = face == 1 ? (inner_poly, -1) : (outer_poly, 1)
    exact, stored = _tah_contact_machine_bracket(T, poly, outward, bracket)
    receipt = (;
        face,
        wall = face == 1 ? :inner : :outer,
        outward_sign = outward,
        exact_time = exact,
        time = stored,
    )
    return receipt, poly
end

function _tah_cartesian_flight(
    mesh::ToroidalAnnulusGrid{T},
    point,
    velocity,
    duration;
    exact_point = false,
) where {T}
    _tah_geometry(mesh)
    Q = _exact_rational
    p =
        exact_point ? map(x -> _tah_exact_cartesian_component(T, x), point) :
        map(x -> Q(_require_finite_real("annular flight position", x, T)), point)
    v = map(x -> _require_finite_real("annular flight velocity", x, T), velocity)
    h = _require_finite_real("annular flight duration", duration, T)
    duration >= 0 && (iszero(duration) || !iszero(h)) ||
        throw(ArgumentError("annular flight duration must be nonnegative and survive conversion"))
    return p, map(Q, v), Q(h)
end

"""
    toroidal_annulus_contact(mesh, point, velocity, duration)

Find the first outward crossing of the annulus along a straight Cartesian
flight `point + t*velocity`, `0 ≤ t ≤ duration`.
Inputs are stored in mesh precision before exact classification. Return
`nothing` if no outward contact occurs, or a receipt with the inner/outer
face, the radial exit sign, a rational isolating interval `exact_time`, and
enclosing mesh-precision times `time`. Endpoints are included. A touch that
stays within the annulus has no outward crossing. A zero-duration query
validates only the start.
"""
function toroidal_annulus_contact(
    mesh::ToroidalAnnulusGrid{T},
    point::NTuple{3,Real},
    velocity::NTuple{3,Real},
    duration::Real,
) where {T}
    p, v, h = _tah_cartesian_flight(mesh, point, velocity, duration)
    contact = _tah_annular_contact(mesh, p, v, h)
    return contact === nothing ? nothing : first(contact)
end

include("toroidal_annulus_specular.jl")
