# Closed Newton–Cotes rules for one, two or three moving axes. On nodes
# -4 through 4, the normalized nine-point weights reproduce centered
# moments 4^(2k)/(2k+1) for k = 0:4. Symmetry gives zero odd moments.
const _PYEE_ORBIT_RULES = (
    ((1, 4, 1), 6),
    ((41, 216, 27, 272, 27, 216, 41), 840),
    ((989, 5888, -928, 10496, -4540, 10496, -928, 5888, 989), 28350),
)

function _pyee_tensor_work(g::YeeGrid{D}, shape) where {D}
    spacing = map(_exact_rational, g.dx)
    cloud = _pyee_map_widths(g, shape) do width
        half_width = _exact_rational(width)
        half_width, 2half_width^2
    end
    return _CompatibleYeeTensorWork(
        spacing,
        map(*, g.n, spacing),
        cloud,
        prod(spacing),
        ntuple(_ -> _PyeeStencilEntry[], Val(D)),
        ntuple(_ -> _PyeeStencilEntry[], Val(D)),
        _PyeeRational[],
        _PyeeKnotStream[],
    )
end

# Fold free-space support into the same periodic incidence orientation as Yee.
# The nodal cloud is the difference of adjacent edge cumulatives. The
# dimensionless edge mass is their derivative difference before division by h.
function _pyee_tensor_stencil!(nodes, edges, x, h, n, period, cloud)
    empty!(nodes)
    edges === nothing || empty!(edges)
    a, twoa2 = cloud
    x = mod(x, period)
    lo, hi = floor(Int, (x - a) / h), floor(Int, (x + a) / h)
    previous = one(x)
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

function _pyee_each_tensor_node(
    f,
    tensor::_CompatibleYeeTensorWork{D},
    g::YeeGrid{D},
    position,
) where {D}
    h, periods, cloud, nodes = tensor.spacing, tensor.periods, tensor.cloud, tensor.nodes
    for d = 1:D
        _pyee_tensor_stencil!(nodes[d], nothing, position[d], h[d], g.n[d], periods[d], cloud[d])
    end
    for row in CartesianIndices(map(length, nodes))
        terms = ntuple(d -> nodes[d][row[d]], Val(D))
        f(CartesianIndex(map(first, terms)), prod(last, terms))
    end
    return nothing
end

function _pyee_tensor_charge!(
    out::Array{_PyeeRational,D},
    species,
    g::YeeGrid{D},
    tensor::_CompatibleYeeTensorWork{D},
) where {D}
    Q = _exact_rational
    fill!(out, zero(_PyeeRational))
    for ps in species, p in eachindex(ps.weight)
        charge = Q(ps.q) * Q(ps.weight[p])
        iszero(charge) && continue
        position = ntuple(d -> Q(ps.x[d][p]), Val(D))
        _pyee_each_tensor_node(tensor, g, position) do i, coefficient
            out[i] += charge * coefficient
        end
    end
    return out
end

function _pyee_orbit_charge!(
    out::Array{_PyeeRational,D},
    species,
    positions::NTuple{D,Vector{_PyeeRational}},
    st,
) where {D}
    Q = _exact_rational
    tensor = st.work.tensor::_CompatibleYeeTensorWork{D}
    fill!(out, zero(_PyeeRational))
    marker = 0
    for ps in species, p in eachindex(ps.weight)
        marker += 1
        charge = Q(ps.q) * Q(ps.weight[p])
        iszero(charge) && continue
        slot = marker
        position = ntuple(d -> positions[d][slot], Val(D))
        _pyee_each_tensor_node(tensor, st.g, position) do i, coefficient
            out[i] += charge * coefficient
        end
    end
    _pyee_add_background!(out, st._background, st.g)
    return out
end

function _pyee_tensor_knots!(tensor::_CompatibleYeeTensorWork, x, travel, limit)
    knots, streams = tensor.knots, tensor.streams
    empty!(knots)
    empty!(streams)
    push!(knots, zero(_PyeeRational))
    for d in eachindex(travel)
        distance = travel[d]
        iszero(distance) && continue
        h, a = tensor.spacing[d], first(tensor.cloud[d])
        for offset in (-a, zero(a), a)
            start, stop = minmax(x[d] + offset, x[d] + distance + offset)
            # Keep only strict interior crossings. Index arithmetic is unbounded
            # even when a finite particle displacement spans many periods.
            lo, hi = floor(BigInt, start / h) + 1, ceil(BigInt, stop / h) - 1
            count = hi - lo + 1
            count < limit || throw(_CompatibleYeeTrialError(:orbit_segment_limit))
            count > 0 || continue
            first_cell = distance > 0 ? lo : hi
            time = (first_cell * h - offset - x[d]) / distance
            interval = count > 1 ? h / abs(distance) : zero(h)
            push!(streams, _PyeeKnotStream(time, interval, Int(count)))
        end
    end
    # Each stream is increasing in time, including paths moving backwards in
    # space. Consume every stream at a coincident knot before continuing.
    while !isempty(streams)
        time = minimum(stream -> stream.time, streams)
        length(knots) < limit || throw(_CompatibleYeeTrialError(:orbit_segment_limit))
        push!(knots, time)
        for i in reverse(eachindex(streams))
            stream = streams[i]
            stream.time == time || continue
            if stream.remaining == 1
                deleteat!(streams, i)
            else
                streams[i] = _PyeeKnotStream(
                    stream.time + stream.interval,
                    stream.interval,
                    stream.remaining - 1,
                )
            end
        end
    end
    push!(knots, one(_PyeeRational))
    return knots
end

# One varying factor has degree at most three. The rules have exactness
# degrees 3, 7 and 9 and share evaluations at consecutive segment endpoints.
function _pyee_tensor_samples(f, tensor, x::NTuple{D}, travel, limit) where {D}
    moving = count(x -> !iszero(x), travel)
    if iszero(moving)
        f(x, one(_PyeeRational))
        return nothing
    end
    knots = _pyee_tensor_knots!(tensor, x, travel, limit)
    weights, denominator = _PYEE_ORBIT_RULES[moving]
    subdivisions = length(weights) - 1
    previous_width = zero(_PyeeRational)
    for k = 2:length(knots)
        lower, upper = knots[k-1], knots[k]
        width = upper - lower
        position = ntuple(d -> x[d] + lower * travel[d], Val(D))
        f(position, (previous_width * last(weights) + width * first(weights)) / denominator)
        for j = 2:subdivisions
            t = lower + ((j - 1) * width) / subdivisions
            position = ntuple(d -> x[d] + t * travel[d], Val(D))
            f(position, width * weights[j] / denominator)
        end
        previous_width = width
    end
    endpoint = ntuple(d -> x[d] + travel[d], Val(D))
    f(endpoint, previous_width * last(weights) / denominator)
    return nothing
end

struct _PyeeTensorLegBalance{D}
    rows::Dict{CartesianIndex{D},_PyeeRational}
    face_scale::NTuple{D,_PyeeRational}
end

@inline _pyee_tensor_continuity!(w, g, ::Nothing, c, i, coefficient, contribution) = nothing

@inline function _pyee_tensor_continuity!(
    w,
    g::YeeGrid{D},
    path_bound::NTuple{D,_PyeeRational},
    c,
    i,
    coefficient,
    contribution,
) where {D}
    c <= D && !iszero(path_bound[c]) || return nothing
    # The three-moving-axis rule has signed weights.
    bound = path_bound[c] * abs(coefficient)
    indices = _yee_difference_indices(i, c, g, true)
    indices === nothing && error("compatible Yee current has no spatial edge")
    next = first(indices)
    w.kinematic_bound[i] += bound
    w.kinematic_bound[next] += bound
    return nothing
end

@inline function _pyee_tensor_continuity!(
    w,
    g,
    leg::_PyeeTensorLegBalance{D},
    c,
    i,
    coefficient,
    contribution,
) where {D}
    c <= D && !iszero(contribution) || return nothing
    transfer = leg.face_scale[c] * contribution
    indices = _yee_difference_indices(i, c, g, true)
    indices === nothing && error("compatible Yee subcycle current has no spatial edge")
    next = first(indices)
    _pyee_orbit_balance!(leg.rows, i, transfer)
    _pyee_orbit_balance!(leg.rows, next, -transfer)
    return nothing
end

function _pyee_couple_tensor_segment!(
    w,
    g::YeeGrid{D},
    tensor::_CompatibleYeeTensorWork{D},
    limit,
    row,
    x,
    travel,
    flux,
    continuity,
) where {D}
    h, periods, cloud = tensor.spacing, tensor.periods, tensor.cloud
    nodes, edges = tensor.nodes, tensor.edges
    _pyee_tensor_samples(tensor, x, travel, limit) do position, weight
        for d = 1:D
            _pyee_tensor_stencil!(
                nodes[d],
                edges[d],
                position[d],
                h[d],
                g.n[d],
                periods[d],
                cloud[d],
            )
        end
        for c = 1:3
            electric = ntuple(d -> _yee_node(true, c, d) ? nodes[d] : edges[d], Val(D))
            # In 2D the in-plane magnetic rows share the in-plane E bases.
            magnetic_component = D == 2 && c <= 2 ? 3 - c : 0
            for stencil_row in CartesianIndices(map(length, electric))
                terms = ntuple(d -> electric[d][stencil_row[d]], Val(D))
                i = CartesianIndex(map(first, terms))
                coefficient = weight * prod(last, terms)
                contribution = flux[c] * coefficient
                w.exact_current[c][i] += contribution
                w.Ep[c][row] += w.mean_E[c][i] * coefficient
                if magnetic_component != 0
                    w.Bp[magnetic_component][row] += w.mean_B[magnetic_component][i] * coefficient
                end
                _pyee_tensor_continuity!(w, g, continuity, c, i, coefficient, contribution)
            end
        end
        for c = (D == 2 ? 3 : 1):3
            magnetic = ntuple(d -> _yee_node(false, c, d) ? nodes[d] : edges[d], Val(D))
            for stencil_row in CartesianIndices(map(length, magnetic))
                terms = ntuple(d -> magnetic[d][stencil_row[d]], Val(D))
                i = CartesianIndex(map(first, terms))
                w.Bp[c][row] += w.mean_B[c][i] * weight * prod(last, terms)
            end
        end
    end
    return nothing
end

function _pyee_couple_tensor!(
    w::_CompatibleYeeWork{T,D},
    species,
    g::YeeGrid{D,T},
    limit::Int,
) where {T,D}
    Q = _exact_rational
    tensor = w.tensor::_CompatibleYeeTensorWork{D}
    h, volume = tensor.spacing, tensor.volume
    foreach(a -> fill!(a, zero(_PyeeRational)), (w.exact_current..., w.Ep..., w.Bp...))
    fill!(w.kinematic_bound, zero(_PyeeRational))
    cursor = 0
    for ps in species, p in eachindex(ps.weight)
        cursor += 1
        row = cursor
        x = ntuple(d -> Q(ps.x[d][p]), Val(D))
        travel = ntuple(d -> w.lift[d][row] - x[d], Val(D))
        charge = Q(ps.q) * Q(ps.weight[p])
        flux = ntuple(c -> charge * w.average_velocity[c][row] / volume, 3)
        path_bound = ntuple(d -> abs(charge * w.path_error[d][row]) / h[d], Val(D))
        _pyee_couple_tensor_segment!(w, g, tensor, limit, row, x, travel, flux, path_bound)
    end
    return nothing
end

function _pyee_couple_tensor_orbits!(st, orbit::_PyeeTensorOrbitWork{D}) where {D}
    w, g, Q = st.work, st.g, _exact_rational
    tensor = w.tensor::_CompatibleYeeTensorWork{D}
    counts = st.orbit_schedule::Tuple{Vararg{Int}}
    limit, volume = st.max_orbit_segments, tensor.volume
    # A leg contributes its current averaged over the macro interval. The
    # macro duration and face area recover its integrated incidence.
    leg = _PyeeTensorLegBalance(orbit.balance, map(h -> w.tau * volume / h, tensor.spacing))
    foreach(
        a -> fill!(a, zero(_PyeeRational)),
        (w.exact_current..., w.Ep..., w.Bp..., w.kinematic_bound),
    )
    particle_base = slot_base = 0
    for (s, old) in enumerate(w.old_species)
        n, count = nparticles(old), counts[s]
        iszero(n) && continue
        for k = 1:count
            for p = 1:n
                row = slot_base + p
                x = ntuple(d -> orbit.origins[d][row], Val(D))
                travel = ntuple(d -> w.lift[d][row] - x[d], Val(D))
                charge = Q(old.q) * Q(old.weight[p])
                density = charge / (count * volume)
                flux = ntuple(c -> density * w.average_velocity[c][row], Val(3))
                moving_charge = !iszero(charge) && any(!iszero, travel)
                if moving_charge
                    empty!(leg.rows)
                    endpoint = if k == count
                        marker = particle_base + p
                        ntuple(d -> orbit.endpoint[d][marker], Val(D))
                    else
                        ntuple(d -> orbit.origins[d][row+n], Val(D))
                    end
                    _pyee_each_tensor_node(tensor, g, x) do i, coefficient
                        _pyee_orbit_balance!(leg.rows, i, -charge * coefficient)
                    end
                    _pyee_each_tensor_node(tensor, g, endpoint) do i, coefficient
                        _pyee_orbit_balance!(leg.rows, i, charge * coefficient)
                    end
                end
                _pyee_couple_tensor_segment!(
                    w,
                    g,
                    tensor,
                    limit,
                    row,
                    x,
                    travel,
                    flux,
                    moving_charge ? leg : nothing,
                )
                !moving_charge ||
                    all(iszero, values(leg.rows)) ||
                    error(
                        "compatible Yee tensor particle subinterval violates exact cloud continuity",
                    )
            end
            slot_base += n
        end
        particle_base += n
    end
    return nothing
end

# Split the required divergence correction into successive axis line means
# and zero-mean remainders. A cyclic prefix integrates each remainder and its
# centered correction broadcasts over the already averaged axes.
function _pyee_tensor_divergence!(
    fields::NTuple{3,Array{T,D}},
    scratch,
    target,
    g::YeeGrid{D},
    forward,
    failure,
) where {T,D}
    Q = _exact_rational
    h = map(Q, g.dx)
    volume = prod(h)
    target === nothing ||
        iszero(sum(target)) ||
        throw(ArgumentError("compatible Yee tensor divergence requires a neutral source"))
    residual, primitive = scratch[1], scratch[2]
    for i in CartesianIndices(residual)
        source = target === nothing ? zero(_PyeeRational) : target[i] / volume
        residual[i] = source - _pyee_divergence(fields, i, g, forward)
    end
    for d = 1:D
        n = g.n[d]
        coarse = CartesianIndices(ntuple(k -> k <= d ? 1 : g.n[k], Val(D)))
        for base in coarse
            line_index(j) = CartesianIndex(Base.setindex(Tuple(base), j, d))
            line_mean = sum(j -> residual[line_index(j)], 1:n) / n
            prefix = total = zero(_PyeeRational)
            primitive[base] = prefix
            for j = 2:n
                source_index = line_index(forward ? j - 1 : j)
                prefix += h[d] * (residual[source_index] - line_mean)
                primitive[line_index(j)] = prefix
                total += prefix
            end
            center = total / n
            for j = 1:n
                primitive[line_index(j)] -= center
            end
            residual[base] = line_mean
        end
        # Later axes consume mean residuals from the complete original field.
        # Round only this component's complete representable endpoint.
        for i in CartesianIndices(fields[d])
            parent = CartesianIndex(ntuple(k -> k < d ? 1 : i[k], Val(D)))
            value = _from_exact(T, Q(fields[d][i]) + primitive[parent])
            isfinite(value) || throw(failure)
            fields[d][i] = value
        end
    end
    return nothing
end
