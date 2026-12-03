const _AdaptiveYeeVector = NTuple{3,_CompositeQ}

struct _AdaptiveYeeHodgeBlock
    entities::Vector{Int}
    weights::Vector{_CompositeQ}
    consistency::Vector{_AdaptiveYeeVector}
    volume::_CompositeQ
    lumped::Bool

    function _AdaptiveYeeHodgeBlock(
        entities::Vector{Int},
        weights::Vector{_CompositeQ},
        consistency::Vector{_AdaptiveYeeVector},
        volume::_CompositeQ,
        lumped::Bool,
    )
        return new(entities, weights, consistency, volume, lumped)
    end
end

struct _AdaptiveYeeFormHodge
    blocks::Vector{_AdaptiveYeeHodgeBlock}
    directions::Vector{Int}
    measures::Vector{_CompositeQ}
    diagonal::Vector{_CompositeQ}
    scales::Union{Nothing,Vector{_CompositeQ}}
    lumped::Bool

    function _AdaptiveYeeFormHodge(
        blocks::Vector{_AdaptiveYeeHodgeBlock},
        directions::Vector{Int},
        measures::Vector{_CompositeQ},
        diagonal::Vector{_CompositeQ},
        scales::Union{Nothing,Vector{_CompositeQ}},
        lumped::Bool,
    )
        return new(blocks, directions, measures, diagonal, scales, lumped)
    end
end

struct _AdaptiveYeeHodge
    electric::_AdaptiveYeeFormHodge
    magnetic::_AdaptiveYeeFormHodge
    free_edges::BitVector
    free_faces::BitVector
    free_vertices::BitVector
end

_ayh_direction(axis, amount) = ntuple(d -> d == axis ? amount : zero(_CompositeQ), 3)

function _ayh_face_corners(topology, face)
    corners = Int[]
    previous = topology.edges[last(face.edges).first].axis
    for (id, sign) in face.edges
        edge = topology.edges[id]
        if edge.axis != previous
            push!(corners, edge.vertices[sign > 0 ? 1 : 2])
        end
        previous = edge.axis
    end
    length(corners) == 4 ||
        throw(ArgumentError("adaptive vacuum metric requires four true corners on each face tile"))
    return corners
end

function _ayh_edge_tree(topology, entities, vertices, indices)
    adjacency = [Pair{Int,Int}[] for _ in vertices]
    for (row, id) in enumerate(entities)
        tail, head = topology.edges[id].vertices
        i, j = indices[tail], indices[head]
        push!(adjacency[i], j => row)
        push!(adjacency[j], i => row)
    end
    parent = zeros(Int, length(vertices))
    parent_edge = zeros(Int, length(vertices))
    parent[1] = 1
    order = Int[1]
    cursor = 1
    while cursor <= length(order)
        i = order[cursor]
        for (j, row) in adjacency[i]
            iszero(parent[j]) || continue
            parent[j], parent_edge[j] = i, row
            push!(order, j)
        end
        cursor += 1
    end
    length(order) == length(vertices) ||
        throw(ArgumentError("adaptive Yee leaf edge graph is disconnected"))
    return parent, parent_edge, order
end

function _ayh_electric_consistency(topology, entities, weights, desired, lengths, directions)
    # Start with tensor lumping. Its discrepancy from the face trace is a
    # balanced nodal load, which can be corrected by flows on a spanning tree.
    rows = [
        _ayh_direction(directions[id], weights[i] * lengths[id]) for (i, id) in enumerate(entities)
    ]
    vertices = sort!(unique!([v for id in entities for v in topology.edges[id].vertices]))
    indices = Dict(v => i for (i, v) in enumerate(vertices))
    zero_vector = ntuple(_ -> zero(_CompositeQ), 3)
    residual = [get(desired, v, zero_vector) for v in vertices]
    for (id, row) in zip(entities, rows)
        tail, head = topology.edges[id].vertices
        i, j = indices[tail], indices[head]
        residual[i] = map(+, residual[i], row)
        residual[j] = map(-, residual[j], row)
    end
    all(row -> all(iszero, row), residual) && return rows
    parent, parent_edge, order = _ayh_edge_tree(topology, entities, vertices, indices)
    for index = length(order):-1:2
        i = order[index]
        row = parent_edge[i]
        edge = topology.edges[entities[row]]
        adjustment = edge.vertices[2] == vertices[i] ? residual[i] : map(-, residual[i])
        rows[row] = map(+, rows[row], adjustment)
        p = parent[i]
        residual[p] = map(+, residual[p], residual[i])
    end
    all(iszero, residual[1]) ||
        throw(ArgumentError("adaptive vacuum electric trace has an unbalanced constant load"))
    return rows
end

function _ayh_block(entities, weights, consistency, volume, measures, directions)
    constant = fill(zero(_CompositeQ), 3, 3)
    reference = fill(zero(_CompositeQ), 3)
    lumped = true
    for (id, weight, row) in zip(entities, weights, consistency)
        axis, measure = directions[id], measures[id]
        weight > 0 || throw(ArgumentError("adaptive vacuum Hodge requires positive local weights"))
        for d = 1:3
            constant[axis, d] += measure * row[d]
        end
        reference[axis] += weight * measure^2
        lumped &= row == _ayh_direction(axis, weight * measure)
    end
    for i = 1:3, j = 1:3
        constant[i, j] == (i == j ? volume : zero(_CompositeQ)) ||
            throw(ArgumentError("adaptive vacuum Hodge constant consistency differs"))
    end
    all(==(volume), reference) ||
        throw(ArgumentError("adaptive vacuum Hodge lost its directional volume partition"))
    return _AdaptiveYeeHodgeBlock(entities, weights, consistency, volume, lumped)
end

@inline _ayh_scale(weight, ::Nothing) = weight
@inline _ayh_scale(weight, scale) = scale * weight

function _ayh_reference_diagonal(blocks, count, scales = nothing)
    diagonal = fill(zero(_CompositeQ), count)
    for (k, block) in enumerate(blocks)
        scale = scales === nothing ? nothing : scales[k]
        scale !== nothing && iszero(scale) && continue
        for (id, weight) in zip(block.entities, block.weights)
            diagonal[id] += _ayh_scale(weight, scale)
        end
    end
    return diagonal
end

function _ayh_form(blocks, directions, measures, scales)
    diagonal = _ayh_reference_diagonal(blocks, length(directions), scales)
    all(>(zero(_CompositeQ)), diagonal) ||
        throw(ArgumentError("adaptive vacuum Hodge has an entity without positive support"))
    lumped = all(block -> block.lumped, blocks)
    return _AdaptiveYeeFormHodge(blocks, directions, measures, diagonal, scales, lumped)
end

function _amv_hodge(
    topology::AdaptiveYeeTopology,
    permittivity::Union{Nothing,Vector{_CompositeQ}},
    inverse_permeability::Union{Nothing,Vector{_CompositeQ}},
)
    edge_directions = [edge.axis for edge in topology.edges]
    face_directions = [face.axis for face in topology.faces]
    edge_lengths = [edge.upper[edge.axis] - edge.lower[edge.axis] for edge in topology.edges]
    face_sizes = [map(-, face.upper, face.lower) for face in topology.faces]
    face_areas = [
        size[mod1(d + 1, 3)] * size[mod1(d + 2, 3)] for
        (d, size) in zip(face_directions, face_sizes)
    ]
    free_edges = trues(length(edge_directions))
    free_faces = trues(length(face_directions))
    free_vertices = trues(length(topology.vertices))

    lengths = map(_exact_rational, topology.L)
    cell_sizes = [
        ntuple(d -> lengths[d] / (BigInt(topology.nbase[d]) << address[1]), 3) for
        address in topology.addresses
    ]
    cell_centers = [
        ntuple(d -> size[d] * (BigInt(address[2][d]) - 1) + size[d] / 2, 3) for
        (size, address) in zip(cell_sizes, topology.addresses)
    ]
    electric_weights = [Dict{Int,_CompositeQ}() for _ in cell_sizes]
    electric_traces = [Dict{Int,_AdaptiveYeeVector}() for _ in cell_sizes]
    face_centers = [map((l, u) -> (l + u) / 2, face.lower, face.upper) for face in topology.faces]
    face_corners = [_ayh_face_corners(topology, face) for face in topology.faces]
    zero_vector = ntuple(_ -> zero(_CompositeQ), 3)
    for (f, face) in enumerate(topology.faces)
        axis, area = face.axis, face_areas[f]
        if any(iszero, face.cells)
            free_faces[f] = false
            for (e, _) in face.edges
                free_edges[e] = false
                tail, head = topology.edges[e].vertices
                free_vertices[tail] = free_vertices[head] = false
            end
        end
        for (cell, sign) in zip(face.cells, (1, -1))
            iszero(cell) && continue
            weights, trace = electric_weights[cell], electric_traces[cell]
            for (e, _) in face.edges
                direction, length = edge_directions[e], edge_lengths[e]
                weight = area * cell_sizes[cell][axis] / (8face_sizes[f][direction] * length)
                weights[e] = get(weights, e, zero(_CompositeQ)) + weight
            end
            contribution = _ayh_direction(axis, sign * area / 4)
            for v in face_corners[f]
                trace[v] = map(+, get(trace, v, zero_vector), contribution)
            end
        end
    end

    edge_blocks = _AdaptiveYeeHodgeBlock[]
    face_blocks = _AdaptiveYeeHodgeBlock[]
    for (cell, faces) in enumerate(topology.cell_faces)
        volume, center = topology.cell_volumes[cell], cell_centers[cell]
        weights, desired = electric_weights[cell], electric_traces[cell]
        entities = sort!(collect(keys(weights)))
        edge_weights = [weights[id] for id in entities]
        edge_rows = _ayh_electric_consistency(
            topology,
            entities,
            edge_weights,
            desired,
            edge_lengths,
            edge_directions,
        )
        push!(
            edge_blocks,
            _ayh_block(entities, edge_weights, edge_rows, volume, edge_lengths, edge_directions),
        )

        face_ids = [id for (id, _) in faces]
        face_weights =
            [cell_sizes[cell][face_directions[id]] / (2face_areas[id]) for id in face_ids]
        face_rows = _AdaptiveYeeVector[]
        for (id, sign) in faces
            axis, point = face_directions[id], face_centers[id]
            if sign < 0 && topology.periodic_axes[axis] && point[axis] == lengths[axis]
                point = Base.setindex(point, zero(_CompositeQ), axis)
            end
            push!(face_rows, map((x, y) -> sign * (x - y), point, center))
        end
        push!(
            face_blocks,
            _ayh_block(face_ids, face_weights, face_rows, volume, face_areas, face_directions),
        )
    end
    return _AdaptiveYeeHodge(
        _ayh_form(edge_blocks, edge_directions, edge_lengths, permittivity),
        _ayh_form(face_blocks, face_directions, face_areas, inverse_permeability),
        free_edges,
        free_faces,
        free_vertices,
    )
end

function _ayh_apply(hodge::_AdaptiveYeeFormHodge, input, scales = hodge.scales)
    if hodge.lumped && scales === hodge.scales
        return [hodge.diagonal[i] * input[i] for i in eachindex(hodge.diagonal)]
    end
    output = fill(zero(_CompositeQ), length(hodge.diagonal))
    average = fill(zero(_CompositeQ), 3)
    correction = similar(average)
    for (k, block) in enumerate(hodge.blocks)
        scale = scales === nothing ? nothing : scales[k]
        scale !== nothing && iszero(scale) && continue
        if block.lumped
            for (id, weight) in zip(block.entities, block.weights)
                output[id] += _ayh_scale(weight * input[id], scale)
            end
            continue
        end

        # M x = D y + Q (average - R' D y / volume), where
        # average = Q' x / volume and y = x - R average.
        fill!(average, zero(_CompositeQ))
        for (id, row) in zip(block.entities, block.consistency), d = 1:3
            average[d] += row[d] * input[id] / block.volume
        end
        copyto!(correction, average)
        for (id, weight) in zip(block.entities, block.weights)
            axis, measure = hodge.directions[id], hodge.measures[id]
            z = weight * (input[id] - measure * average[axis])
            output[id] += _ayh_scale(z, scale)
            correction[axis] -= measure * z / block.volume
        end
        for (id, row) in zip(block.entities, block.consistency), d = 1:3
            output[id] += _ayh_scale(row[d] * correction[d], scale)
        end
    end
    return output
end

function _ayh_upper_bound(hodge)
    bound = one(_CompositeQ)
    for block in hodge.blocks
        block.lumped && continue
        gamma = sum(
            i -> sum(abs2, block.consistency[i]) / (block.volume * block.weights[i]),
            eachindex(block.weights);
            init = zero(_CompositeQ),
        )
        bound = max(bound, 2 + 3gamma)
    end
    return bound
end

_ayh_dot(x, y) = sum(i -> x[i] * y[i], eachindex(x); init = zero(_CompositeQ))

function _ayh_inverse(hodge, free, rhs, scales = hodge.scales)
    diagonal =
        scales === hodge.scales ? hodge.diagonal :
        _ayh_reference_diagonal(hodge.blocks, length(hodge.diagonal), scales)
    if hodge.lumped
        return [free[i] ? rhs[i] / diagonal[i] : zero(_CompositeQ) for i in eachindex(rhs)]
    end
    return _ayh_positive_solve(input -> _ayh_apply(hodge, input, scales), diagonal, free, rhs)
end

function _ayh_positive_solve(apply, diagonal, free, rhs)
    # The restricted operator is SPD. Exact preconditioned CG terminates
    # within the free dimension. All removed rows remain zero.
    result = fill(zero(_CompositeQ), length(rhs))
    residual = [free[i] ? rhs[i] : zero(_CompositeQ) for i in eachindex(rhs)]
    all(iszero, residual) && return result
    z = [free[i] ? residual[i] / diagonal[i] : zero(_CompositeQ) for i in eachindex(rhs)]
    direction = copy(z)
    rho = _ayh_dot(residual, z)
    for _ = 1:count(free)
        image = apply(direction)
        for i in eachindex(image)
            free[i] || (image[i] = zero(_CompositeQ))
        end
        contraction = _ayh_dot(direction, image)
        contraction > 0 || throw(ArgumentError("adaptive Yee restricted operator is not positive"))
        alpha = rho / contraction
        for i in eachindex(result)
            result[i] += alpha * direction[i]
            residual[i] -= alpha * image[i]
        end
        all(iszero, residual) && return result
        for i in eachindex(z)
            free[i] && (z[i] = residual[i] / diagonal[i])
        end
        next_rho = _ayh_dot(residual, z)
        beta = next_rho / rho
        for i in eachindex(direction)
            direction[i] = z[i] + beta * direction[i]
        end
        rho = next_rho
    end
    throw(ArgumentError("adaptive Yee solve did not reach the exact restricted equation"))
end
