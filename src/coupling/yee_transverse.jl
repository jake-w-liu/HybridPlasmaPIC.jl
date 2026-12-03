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

# Caller validates the complete field once. PEC endpoint E is stored zero;
# G0 needs no delta/h factor and no wall renormalization.
function _yee_cloud_nodal_rational(E, x, g::YeeGrid{1}, shape::YeeTriangularCloud)
    h = _exact_rational(g.L[1]) / g.n[1]
    a, position = _exact_rational(shape.half_width), _exact_rational(x)
    twoa2 = 2a^2
    total = zero(h)
    nodes = _yee_cloud_node_span(position, position, h, a, g.n[1])
    first_node = first(nodes)
    previous = _yee_cloud_R(position - (first_node - 1) * h, a, twoa2)
    current = _yee_cloud_R(position - first_node * h, a, twoa2)
    for node in nodes
        following = _yee_cloud_R(position - (node + 1) * h, a, twoa2)
        coefficient = (previous - 2 * current + following) / h
        total += _exact_rational(E[node+1]) * coefficient
        previous, current = current, following
    end
    return total
end

# Complete original signed current entries. No per-particle grid matrices or
# physical partial currents are published; final PEC endpoints remain zero.
function _yee_transverse_impulse!(out, species, candidates, g::YeeGrid{1,T}, shape, dt::T) where {T}
    start, finish = map(ps -> ps.x[1], species), map(ps -> ps.x[1], candidates)
    return _yee_transverse_impulse!(out, species, candidates, g, shape, dt, start, finish)
end

function _yee_transverse_impulse!(
    out,
    species,
    velocities,
    g::YeeGrid{1,T},
    shape,
    dt,
    start,
    finish,
) where {T}
    h, delta = _exact_rational(g.L[1]) / g.n[1], _exact_rational(g.dx[1])
    a, tau = _exact_rational(shape.half_width), _exact_rational(dt)
    twoa2, path_denom = 2a^2, 24a^2
    sums = ntuple(_ -> zeros(Rational{BigInt}, g.n[1] + 1), 2)
    for (ps, motion, before, after) in zip(species, velocities, start, finish),
        p in eachindex(ps.weight)

        charge = _exact_rational(ps.q) * _exact_rational(ps.weight[p])
        iszero(charge) && continue
        x, y = _exact_rational(before[p]), _exact_rational(after[p])
        factors = ntuple(c -> charge * tau * _exact_rational(motion.v[c+1][p]) / delta, 2)
        _yee_add_transverse_segment!(sums, x, y, factors, h, a, twoa2, path_denom, g.n[1])
    end
    return _yee_store_transverse_impulse!(out, sums, T)
end

function _yee_add_transverse_segment!(sums, x, y, factors, h, a, twoa2, path_denom, n)
    all(iszero, factors) && return nothing
    nodes = _yee_cloud_node_span(x, y, h, a, n)
    first_node = first(nodes)
    if x == y
        previous = _yee_cloud_R(x - (first_node - 1) * h, a, twoa2)
        current = _yee_cloud_R(x - first_node * h, a, twoa2)
        for node in nodes
            following = _yee_cloud_R(x - (node + 1) * h, a, twoa2)
            coefficient = (previous - 2 * current + following) / h
            for c = 1:2
                sums[c][node+1] += factors[c] * coefficient
            end
            previous, current = current, following
        end
    else
        previous_x = _yee_cloud_path_primitive(x - (first_node - 1) * h, a, path_denom)
        current_x = _yee_cloud_path_primitive(x - first_node * h, a, path_denom)
        previous_y = _yee_cloud_path_primitive(y - (first_node - 1) * h, a, path_denom)
        current_y = _yee_cloud_path_primitive(y - first_node * h, a, path_denom)
        scale = inv(y - x)
        for node in nodes
            following_x = _yee_cloud_path_primitive(x - (node + 1) * h, a, path_denom)
            following_y = _yee_cloud_path_primitive(y - (node + 1) * h, a, path_denom)
            primitive_x = (previous_x - 2 * current_x + following_x) / h
            primitive_y = (previous_y - 2 * current_y + following_y) / h
            coefficient = (primitive_y - primitive_x) * scale
            for c = 1:2
                sums[c][node+1] += factors[c] * coefficient
            end
            previous_x, current_x = current_x, following_x
            previous_y, current_y = current_y, following_y
        end
    end
    return nothing
end

function _yee_store_transverse_impulse!(out, sums, ::Type{T}) where {T}
    for c = 1:2, i in eachindex(out[c+1])
        value = _from_exact(T, sums[c][i])
        isfinite(value) || throw(ArgumentError("Yee transverse impulse does not round finite"))
        out[c+1][i] = value
    end
    return nothing
end
