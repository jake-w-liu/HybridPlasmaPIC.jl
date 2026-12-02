const _PyeeRational = Rational{BigInt}
const _PYEE_ORBIT_WEIGHTS = (41, 216, 27, 272, 27, 216, 41)
const _PYEE_AXIS_ORBIT_WEIGHTS = (1, 4, 1)

# Fold free-space support into the same periodic incidence orientation as Yee.
# The nodal cloud is the difference of adjacent edge cumulatives. The
# dimensionless edge mass is their derivative difference before division by h.
function _pyee_planar_stencil!(nodes, edges, x, h, n, a)
    empty!(nodes)
    edges === nothing || empty!(edges)
    x = mod(x, n * h)
    lo, hi = floor(Int, (x - a) / h), floor(Int, (x + a) / h)
    previous = one(x)
    twoa2 = 2a^2
    left = x - lo * h
    R = _yee_cloud_R(left, a, twoa2)
    P = edges === nothing ? zero(x) : _yee_cloud_P(left, a, twoa2)
    for j = lo:(hi+1)
        right = left - h
        next_R = _yee_cloud_R(right, a, twoa2)
        cumulative = (R - next_R) / h
        nodal = previous - cumulative
        i = mod(j, n) + 1
        iszero(nodal) || push!(nodes, (i, nodal))
        if edges !== nothing
            next_P = _yee_cloud_P(right, a, twoa2)
            edge = P - next_P
            iszero(edge) || push!(edges, (i, edge))
            P = next_P
        end
        previous, left, R = cumulative, right, next_R
    end
    return nothing
end

function _pyee_charge!(out::Matrix{_PyeeRational}, species, g::YeeGrid{2}, shape)
    Q = _exact_rational
    fill!(out, zero(_PyeeRational))
    h, a = map(Q, g.dx), Q(shape.half_width)
    nodes = ntuple(_ -> Tuple{Int,_PyeeRational}[], 2)
    for ps in species, p in eachindex(ps.weight)
        charge = Q(ps.q) * Q(ps.weight[p])
        iszero(charge) && continue
        for d = 1:2
            _pyee_planar_stencil!(nodes[d], nothing, Q(ps.x[d][p]), h[d], g.n[d], a)
        end
        for (j, Sy) in nodes[2], (i, Sx) in nodes[1]
            out[i, j] += charge * Sx * Sy
        end
    end
    return out
end

function _pyee_planar_knots!(knots, x, travel, h, a, limit)
    empty!(knots)
    push!(knots, zero(_PyeeRational), one(_PyeeRational))
    for d = 1:2
        iszero(travel[d]) && continue
        for offset in (-a, zero(a), a)
            start, stop = minmax(x[d] + offset, x[d] + travel[d] + offset)
            # Keep only strict interior crossings. Index arithmetic is unbounded
            # even when a finite particle displacement spans many periods.
            lo, hi = floor(BigInt, start / h[d]) + 1, ceil(BigInt, stop / h[d]) - 1
            hi - lo + 1 < limit || throw(_CompatibleYeeTrialError(:orbit_segment_limit))
            for k = lo:hi
                push!(knots, (k * h[d] - offset - x[d]) / travel[d])
            end
        end
    end
    unique!(sort!(knots))
    length(knots) - 1 <= limit || throw(_CompatibleYeeTrialError(:orbit_segment_limit))
    return knots
end

# Products of two cloud factors have degree at most six between the union of
# the axis knots. Seven-point closed Newton–Cotes is exact on those pieces.
# One moving axis gives degree at most three and admits Simpson's rule. Share
# each knot evaluation between adjacent closed rules.
function _pyee_planar_samples(f, knots, x, travel, h, a, limit)
    if all(iszero, travel)
        f(x, one(_PyeeRational))
        return nothing
    end
    _pyee_planar_knots!(knots, x, travel, h, a, limit)
    weights, denominator = any(iszero, travel) ?
        (_PYEE_AXIS_ORBIT_WEIGHTS, 6) : (_PYEE_ORBIT_WEIGHTS, 840)
    subdivisions = length(weights) - 1
    previous_width = zero(_PyeeRational)
    for k = 2:length(knots)
        lower, upper = knots[k-1], knots[k]
        width = upper - lower
        position = ntuple(d -> x[d] + lower * travel[d], 2)
        f(position, (previous_width * last(weights) + width * first(weights)) / denominator)
        for j = 2:subdivisions
            t = lower + ((j - 1) * width) / subdivisions
            position = ntuple(d -> x[d] + t * travel[d], 2)
            f(position, width * weights[j] / denominator)
        end
        previous_width = width
    end
    endpoint = ntuple(d -> x[d] + travel[d], 2)
    f(endpoint, previous_width * last(weights) / denominator)
    return nothing
end

function _pyee_couple!(w, species, g::YeeGrid{2}, shape, limit)
    Q = _exact_rational
    h, a = map(Q, g.dx), Q(shape.half_width)
    area = prod(h)
    foreach(a -> fill!(a, zero(_PyeeRational)), (w.exact_current..., w.Ep..., w.Bp...))
    fill!(w.kinematic_bound, zero(_PyeeRational))
    nodes = ntuple(_ -> Tuple{Int,_PyeeRational}[], 2)
    edges = ntuple(_ -> Tuple{Int,_PyeeRational}[], 2)
    knots = _PyeeRational[]
    index = 0
    for ps in species, p in eachindex(ps.weight)
        index += 1
        x = ntuple(d -> Q(ps.x[d][p]), 2)
        travel = ntuple(d -> w.lift[d][index] - x[d], 2)
        charge = Q(ps.q) * Q(ps.weight[p])
        flux = ntuple(c -> charge * w.average_velocity[c][index] / area, 3)
        path_bound = ntuple(d -> abs(charge * w.path_error[d][index]) / h[d], 2)
        _pyee_planar_samples(knots, x, travel, h, a, limit) do position, weight
            for d = 1:2
                _pyee_planar_stencil!(nodes[d], edges[d], position[d], h[d], g.n[d], a)
            end
            for (j, Sy) in nodes[2], (i, Gx) in edges[1]
                coefficient = weight * Gx * Sy
                w.exact_current[1][i, j] += flux[1] * coefficient
                w.Ep[1][index] += w.mean_E[1][i, j] * coefficient
                w.Bp[2][index] += w.mean_B[2][i, j] * coefficient
                bound = path_bound[1] * coefficient
                w.kinematic_bound[i, j] += bound
                w.kinematic_bound[i == g.n[1] ? 1 : i + 1, j] += bound
            end
            for (j, Gy) in edges[2], (i, Sx) in nodes[1]
                coefficient = weight * Sx * Gy
                w.exact_current[2][i, j] += flux[2] * coefficient
                w.Ep[2][index] += w.mean_E[2][i, j] * coefficient
                w.Bp[1][index] += w.mean_B[1][i, j] * coefficient
                bound = path_bound[2] * coefficient
                w.kinematic_bound[i, j] += bound
                w.kinematic_bound[i, j == g.n[2] ? 1 : j + 1] += bound
            end
            for (j, Sy) in nodes[2], (i, Sx) in nodes[1]
                coefficient = weight * Sx * Sy
                w.exact_current[3][i, j] += flux[3] * coefficient
                w.Ep[3][index] += w.mean_E[3][i, j] * coefficient
            end
            for (j, Gy) in edges[2], (i, Gx) in edges[1]
                w.Bp[3][index] += w.mean_B[3][i, j] * (weight * Gx * Gy)
            end
        end
    end
    return nothing
end

# Preserve the x-row means of the first component, and the global mean and
# each row's zero-mean part of the second component. Condition on an exact
# extensive source using periodic incidence prefixes; round only publication
# of a complete component entry. The caller checks represented divergence.
function _pyee_planar_divergence!(
    fields::NTuple{3,Matrix{T}}, scratch, target, g, forward, failure,
) where {T}
    Q = _exact_rational
    nx, ny = g.n
    dx, dy = map(Q, g.dx)
    area = dx * dy
    fx, fy = fields
    target === nothing || iszero(sum(target)) ||
        throw(ArgumentError("compatible Yee planar divergence requires a neutral source"))
    source(i, j) = target === nothing ? zero(_PyeeRational) : target[i, j] / area
    # These arrays hold Maxwell residuals only after endpoint conditioning.
    yline = view(scratch[1], 1, :)
    old_y_means = view(scratch[2], 1, :)
    fill!(yline, zero(_PyeeRational))
    for j = 1:ny
        old_y_means[j] = sum(i -> Q(fy[i, j]), 1:nx) / nx
    end
    if target !== nothing
        for j = 2:ny
            row = forward ? j - 1 : j
            yline[j] = yline[j-1] + dy * sum(i -> source(i, row), 1:nx) / nx
        end
    end
    shift = (sum(old_y_means) - sum(yline)) / ny
    for j = 1:ny
        yline[j] += shift - old_y_means[j]
    end
    xline = view(scratch[3], :, 1)
    xline[1] = zero(_PyeeRational)
    for j = 1:ny
        xmean = sum(i -> Q(fx[i, j]), 1:nx) / nx
        hi, lo = if forward
            (j == ny ? 1 : j + 1, j)
        else
            (j, j == 1 ? ny : j - 1)
        end
        yshift = yline[hi] - yline[lo]
        for i = 2:nx
            column = forward ? i - 1 : i
            ydiff = (Q(fy[column, hi]) - Q(fy[column, lo]) + yshift) / dy
            xline[i] = xline[i-1] + dx * (source(column, j) - ydiff)
        end
        center = xmean - sum(xline) / nx
        for i = 1:nx
            value = _from_exact(T, xline[i] + center)
            isfinite(value) || throw(failure)
            fx[i, j] = value
        end
    end
    for j = 1:ny, i = 1:nx
        value = _from_exact(T, Q(fy[i, j]) + yline[j])
        isfinite(value) || throw(failure)
        fy[i, j] = value
    end
    return nothing
end
