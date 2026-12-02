# P(t) has the sign of the unsquared radial-level residual because
# R0²-r_wall² > 0. Powers are in ascending order throughout this file.
function _tah_contact_terms(mesh, point, velocity, radius)
    Q = _exact_rational
    x, y, z = point
    u, v, w = velocity
    kappa = Q(mesh.elongation)
    z /= kappa
    w /= kappa
    major2 = (x^2 + y^2, 2 * (x * u + y * v), u^2 + v^2)
    R0 = Q(mesh.R0)
    a = major2[1] + z^2 + R0^2 - Q(radius)^2
    b = major2[2] + 2 * z * w
    c = major2[3] + w^2
    return (a, b, c), major2
end

function _tah_contact_polynomial(mesh, point, velocity, radius)
    (a, b, c), major2 = _tah_contact_terms(mesh, point, velocity, radius)
    scale = 4 * _exact_rational(mesh.R0)^2
    return _tah_contact_trim!(_CompositeQ[
        a^2 - scale * major2[1],
        2a * b - scale * major2[2],
        b^2 + 2a * c - scale * major2[3],
        2b * c,
        c^2,
    ])
end

function _tah_contact_trim!(poly)
    while !isempty(poly) && iszero(last(poly))
        pop!(poly)
    end
    return poly
end

function _tah_contact_eval(poly, t)
    value = zero(_CompositeQ)
    for i in reverse(eachindex(poly))
        value = value * t + poly[i]
    end
    return value
end

_tah_contact_derivative(poly) = _CompositeQ[(i - 1) * poly[i] for i in 2:length(poly)]

function _tah_contact_remainder(dividend, divisor)
    remainder = copy(dividend)
    while length(remainder) >= length(divisor)
        shift = length(remainder) - length(divisor)
        scale = last(remainder) / last(divisor)
        for j in eachindex(divisor)
            remainder[shift + j] -= scale * divisor[j]
        end
        _tah_contact_trim!(remainder)
    end
    return remainder
end

function _tah_contact_sturm(poly)
    chain = [poly, _tah_contact_derivative(poly)]
    while true
        remainder = _tah_contact_remainder(chain[end - 1], chain[end])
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

function _tah_contact_first_exit(poly, outward, duration)
    length(poly) > 1 || return nothing
    start = zero(_CompositeQ)
    if iszero(first(poly)) && _tah_contact_side(poly, start, 1) == outward
        return (start, start)
    end
    chain = _tah_contact_sturm(poly)
    brackets = Tuple{_CompositeQ,_CompositeQ,Int}[
        (start, duration, _tah_contact_root_count(chain, start, duration)),
    ]
    while !isempty(brackets)
        lo, hi, roots = pop!(brackets)
        iszero(roots) && continue
        if roots == 1
            _tah_contact_side(poly, lo, lo == hi ? -1 : 1) == -outward &&
                _tah_contact_side(poly, hi, lo == hi ? 1 : -1) == outward && return (lo, hi)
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
    if iszero(_tah_contact_eval(poly, duration)) &&
       _tah_contact_side(poly, duration, -1) == -outward &&
       _tah_contact_side(poly, duration, 1) == outward
        return (duration, duration)
    end
    return nothing
end

function _tah_contact_refine(poly, outward, bracket, split = sum(bracket) / 2)
    lo, hi = bracket
    lo == hi && return bracket
    side = cmp(_tah_contact_eval(poly, split), 0)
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
    while true
        a, b = _tah_contact_machine_times(T, bracket)
        lo, hi = bracket
        lo == hi && return bracket, (a, b)
        if (a == b || nextfloat(a) == b) &&
           !iszero(_tah_contact_eval(poly, lo)) && !iszero(_tah_contact_eval(poly, hi))
            return bracket, (a, b)
        end
        mid = (lo + hi) / 2
        pivot = Q(_from_exact(T, mid))
        if lo < pivot < hi && iszero(_tah_contact_eval(poly, pivot))
            # A representable root need not be on the bisection mesh of h.
            bracket = (pivot, pivot)
        else
            bracket = _tah_contact_refine(poly, outward, bracket, mid)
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
        face, wall = face == 1 ? :inner : :outer, outward_sign = outward,
        exact_time = exact, time = stored,
    )
    return receipt, poly
end

function _tah_cartesian_flight(mesh::ToroidalAnnulusGrid{T}, point, velocity, duration; exact_point = false) where {T}
    _tah_geometry(mesh)
    Q = _exact_rational
    p = map(point) do x
        if exact_point && x isa _CompositeQ
            isfinite(x) || throw(ArgumentError("annular flight position must be finite"))
            return x
        end
        Q(_require_finite_real("annular flight position", x, T))
    end
    v = map(x -> _require_finite_real("annular flight velocity", x, T), velocity)
    h = _require_finite_real("annular flight duration", duration, T)
    duration >= 0 && (iszero(duration) || !iszero(h)) ||
        throw(ArgumentError("annular flight duration must be nonnegative and survive conversion"))
    return p, map(Q, v), Q(h)
end

"""
    toroidal_annulus_contact(mesh, point, velocity, duration)

Find the first outward crossing of the circular or elongated annulus along
a straight Cartesian flight `point + t*velocity`, `0 ≤ t ≤ duration`.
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
