# Private nodal companions of the existing closed-cloud edge primitives.
# Charge keeps endpoint tails; transverse PEC degrees of freedom exclude them.
@inline function _yee_cloud_node(x, node, h, a)
    left, _ = _yee_cloud_edge(x, (node - 1) * h, h, a)
    right, _ = _yee_cloud_edge(x, node * h, h, a)
    return left - right
end
@inline function _yee_cloud_node_path(x, y, node, h, a)
    x == y && return _yee_cloud_node(x, node, h, a)
    primitive(t) =
        _yee_cloud_integrated_edge(t, (node - 1) * h, h, a) -
        _yee_cloud_integrated_edge(t, node * h, h, a)
    return (primitive(y) - primitive(x)) / (y - x)
end
@inline function _yee_cloud_node_span(x, y, h, a, n)
    edges = _yee_cloud_edge_span(x, y, h, a, n)
    return max(1, first(edges)):min(n - 1, last(edges) + 1)
end

# The transverse current of a marker is the mean of the nodal weights of its cloud over the flight.
# A weight is a cubic between two neighboring knots, where the middle or an end of the cloud meets
# a node. With u = a - |x - i*h|, which is linear there, the mean of u^3 from u1 to u2 is
# (u1 + u2)*(u1^2 + u2^2)/4. Only a flight across a knot needs a quotient of its own. The exact sum
# of such quotients would grow with every marker, so each term enters it as two Float64 numbers.
struct _YeeCloudPath
    cells::Int
    h::_PreparedRational
    a::_PreparedRational
    inverse::_PreparedRational # 1/h
    square::_PreparedRational # 1/(2a^2)
    cubic::_PreparedRational # 1/(24a^2)
    metric::_PreparedRational # stored cell length over h
    nearest::Bool
end
function _YeeCloudPath(g::YeeGrid{1}, shape)
    h, a = _exact_rational(g.L[1]) / g.n[1], _exact_rational(shape.half_width)
    numbers = (h, a, inv(h), inv(2a^2), inv(24a^2), _exact_rational(g.dx[1]) / h)
    return _YeeCloudPath(g.n[1], map(_PreparedRational, numbers)..., _boris_accuracy_mode())
end

# A place on the path as it is stored, with its certified value.
struct _YeePathPoint{S}
    stored::S
    bounded::_BoundedDouble
end
_YeePathPoint(x) = _YeePathPoint(x, _bounded(x))
(::_ExactNumber)(x::_YeePathPoint) = _exact_rational(x.stored)
@inline (::_BoundedNumber)(x::_YeePathPoint) = x.bounded
_yee_point_order(x::_YeePathPoint{S}, y::_YeePathPoint{S}) where {S} = cmp(x.stored, y.stored)
_yee_point_order(x::_YeePathPoint, y::_YeePathPoint) =
    cmp(_exact_rational(x.stored), _exact_rational(y.stored))

# The last of the places i*h + side*a that x has reached, between -1 and n + 1.
@inline function _yee_last_knot(path::_YeeCloudPath, x, side::Int)
    place, a, h = x.bounded, path.a.bounded, path.h.bounded
    if path.nearest && all(_bounded_decided, (place, a, h))
        reach = (abs(place.value[1]) + a.value[1]) / h.value[1]
        position = (place.value[1] - side * a.value[1]) / h.value[1]
        # The room exceeds the rounding of the position and the error of the place. Next to a knot
        # the exact numbers decide.
        room = 0x1p-49 * reach
        if reach < 0x1p40 && place.error <= 0x1p-60 * (abs(place.value[1]) + a.value[1])
            knot = floor(position)
            room < position - knot < 1 - room && return Int(clamp(knot, -1.0, path.cells + 1.0))
        end
    end
    exact = (_ExactNumber()(x) - side * path.a.exact) / path.h.exact
    return floor(Int, clamp(exact, -1, path.cells + 1))
end
@inline _yee_last_knots(path, x) = map(side -> _yee_last_knot(path, x, side), (-1, 0, 1))

# The mean weight of one node between the places x and y with the same last knots.
@inline function _yee_mean_node_weight(number::N, path, x, y, (near, cell, far), node) where {N}
    from, to = number(x), number(y)
    place(i) = number(Float64(i)) * number(path.h)
    function tail(i)
        far < i <= near || return number(0.0)
        u1, u2 = if i <= cell
            place(i) - from, place(i) - to
        else
            from - place(i), to - place(i)
        end
        u1, u2 = number(path.a) + u1, number(path.a) + u2
        return (u1 + u2) * (u1 * u1 + u2 * u2) * number(path.cubic)
    end
    middle = tail(node)
    total = tail(node - 1) + tail(node + 1) - (middle + middle)
    if node == cell || node == cell + 1
        mean = (from + to) * number(0.5)
        total += node == cell ? place(node + 1) - mean : mean - place(node - 1)
    end
    return total * number(path.inverse)
end

# The electric and magnetic field that a cloud at rest feels. The weight of an edge is the part of
# the cloud in its cell, and nodes have the same weights as for the current. Above node i lies
# 1 - u^2/(2a^2) where the middle has passed the node, and u^2/(2a^2) where it has not.
@inline function _yee_cloud_fields(number::N, path, fields, x, knots) where {N}
    near, cell, far = knots
    from = number(x)
    function tail(i)
        far < i <= near || return number(0.0)
        place = number(Float64(i)) * number(path.h)
        u = number(path.a) + (i <= cell ? place - from : from - place)
        part = u * u * number(path.square)
        return i <= cell ? -part : part
    end
    zero_field = number(0.0)
    e1 = e2 = e3 = b2 = b3 = zero_field
    for edge = max(0, far):min(path.cells - 1, near)
        weight = tail(edge) - tail(edge + 1)
        edge == cell && (weight += number(1.0))
        e1 += number(fields.E[1][edge+1]) * weight
        b2 += number(fields.B[2][edge+1]) * weight
        b3 += number(fields.B[3][edge+1]) * weight
    end
    for node = max(1, far):min(path.cells - 1, near + 1)
        weight = _yee_mean_node_weight(number, path, x, x, knots, node)
        e2 += number(fields.E[2][node+1]) * weight
        e3 += number(fields.E[3][node+1]) * weight
    end
    metric = number(path.metric)
    return (metric * e1, e2, e3), (zero_field, metric * b2, metric * b3)
end

# Exact sums of the two transverse currents on every node. `rest` takes the rare terms that have
# no accurate pair of Float64 numbers.
struct _YeeTransverseSums
    short::NTuple{2,Vector{_ExactProductSum}}
    rest::NTuple{2,Vector{Rational{BigInt}}}
end
_YeeTransverseSums(cells::Int) = _YeeTransverseSums(
    ntuple(_ -> [_ExactProductSum() for _ = 0:cells], 2),
    ntuple(_ -> zeros(Rational{BigInt}, cells + 1), 2),
)

# `factors(number)` gives the charge times the displacement along y and z, over the cell length.
function _yee_add_transverse_piece!(factors::F, sums, path, x, y, knots) where {F}
    near, _, far = knots
    certified = path.nearest ? factors(_BoundedNumber()) : ntuple(_ -> _BOUNDED_UNDECIDED, 2)
    for node = max(1, far):min(path.cells - 1, near + 1)
        weight = if path.nearest
            _yee_mean_node_weight(_BoundedNumber(), path, x, y, knots, node)
        else
            _BOUNDED_UNDECIDED
        end
        for c = 1:2
            term = certified[c] * weight
            if term.error <= 0x1p-80 * abs(term.value[1])
                for part in term.value
                    iszero(part) || _add_product!(sums.short[c][node+1], part, 1.0)
                end
            else
                exact = _yee_mean_node_weight(_ExactNumber(), path, x, y, knots, node)
                sums.rest[c][node+1] += factors(_ExactNumber())[c] * exact
            end
        end
    end
    return nothing
end

function _yee_add_transverse_segment!(factors::F, sums, path, start, finish) where {F}
    x, y = _YeePathPoint(start), _YeePathPoint(finish)
    order = _yee_point_order(x, y)
    order > 0 && return _yee_add_transverse_segment!(factors, sums, path, finish, start)
    first_knots = _yee_last_knots(path, x)
    last_knots = iszero(order) ? first_knots : _yee_last_knots(path, y)
    first_knots == last_knots &&
        return _yee_add_transverse_piece!(factors, sums, path, x, y, first_knots)
    # Divide the flight at the knots strictly between its ends.
    stop = _exact_rational(finish)
    knots = Rational{BigInt}[]
    for (side, before, after) in zip((-1, 0, 1), first_knots, last_knots), i = (before+1):after
        knot = i * path.h.exact + side * path.a.exact
        knot < stop && push!(knots, knot)
    end
    unique!(sort!(knots))
    function piece!(from, to)
        knots_before = _yee_last_knots(path, from)
        _yee_add_transverse_piece!(sums, path, from, to, knots_before) do number
            share = (number(to) - number(from)) / (number(y) - number(x))
            return map(factor -> factor * share, factors(number))
        end
    end
    isempty(knots) && return piece!(x, y)
    piece!(x, _YeePathPoint(first(knots)))
    for i = 2:length(knots)
        piece!(_YeePathPoint(knots[i-1]), _YeePathPoint(knots[i]))
    end
    return piece!(_YeePathPoint(last(knots)), y)
end

# Marker p of a population, whose charge times the time over the cell length is `rate`.
@inline function _yee_add_transverse_flight!(sums, path, rate, ps, motion, p, start, finish)
    weight, vy, vz = ps.weight[p], motion.v[2][p], motion.v[3][p]
    (iszero(weight) || (iszero(vy) && iszero(vz))) && return nothing
    return _yee_add_transverse_segment!(sums, path, start, finish) do number
        charge = number(rate) * number(weight)
        return charge * number(vy), charge * number(vz)
    end
end

# The transverse entries of the current of all markers. Final PEC endpoints remain zero. A flight
# that ends before the time `dt` has a row in `early` with its own time, its population and place.
function _yee_transverse_impulse!(
    out,
    species,
    velocities,
    g::YeeGrid{1,T},
    shape,
    dt,
    start,
    finish;
    early = (),
) where {T}
    path, sums = _YeeCloudPath(g, shape), _YeeTransverseSums(g.n[1])
    for (s, (ps, motion, before, after)) in enumerate(zip(species, velocities, start, finish))
        charge = _exact_rational(ps.q) / _exact_rational(g.dx[1])
        iszero(charge) && continue
        whole = _PreparedRational(charge * _exact_rational(dt))
        ended = Dict{Int,_PreparedRational}(
            p => _PreparedRational(charge * time) for (time, k, p) in early if k == s
        )
        for p in eachindex(ps.weight)
            rate = get(ended, p, whole)
            _yee_add_transverse_flight!(sums, path, rate, ps, motion, p, before[p], after[p])
        end
    end
    return _yee_store_transverse_impulse!(out, sums, T)
end

function _yee_store_transverse_impulse!(out, sums, ::Type{T}) where {T}
    for c = 1:2, i in eachindex(out[c+1])
        value = _from_exact(T, _exact_rational(sums.short[c][i]) + sums.rest[c][i])
        isfinite(value) || throw(ArgumentError("Yee transverse impulse does not round finite"))
        out[c+1][i] = value
    end
    return nothing
end
