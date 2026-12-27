const _AdaptiveYeeVector = NTuple{3,_CompositeQ}
const _AdaptiveYeeConstitutiveProfile =
    Union{Nothing,Vector{_CompositeQ},Vector{_AdaptiveYeeVector}}

# The mass matrix of one leaf is D + (Q P' + P Q')/V with the diagonal D of the weights, the
# consistency rows Q and P = (1 + α) Q/2 - D R, where R holds the constant fields.
# D includes the residual scale α. A lumped leaf has α = 1 and P = 0.
# The integers are D over one unit, and Q and P over another one. `factors` turns them back.
struct _AdaptiveYeeHodgeBlock
    entities::Vector{Int}
    weights::Vector{_CompositeQ}
    consistency::Vector{_AdaptiveYeeVector}
    volume::_CompositeQ
    stabilization::_CompositeQ
    lumped::Bool
    diagonal::Vector{BigInt}
    rows::Array{BigInt,3}
    factors::NTuple{2,_CompositeQ}

    function _AdaptiveYeeHodgeBlock(
        entities::Vector{Int},
        weights::Vector{_CompositeQ},
        consistency::Vector{_AdaptiveYeeVector},
        volume::_CompositeQ,
        lumped::Bool,
        corrections::Vector{_AdaptiveYeeVector},
        stabilization::_CompositeQ,
    )
        diagonal, unit = _common_integers(weights)
        pair = lumped ? Vector{_AdaptiveYeeVector}[] : [consistency, corrections]
        rows, row_unit =
            _common_integers([side[i][d] for d = 1:3, i in eachindex(entities), side in pair])
        factors = (1 // unit, lumped ? zero(volume) : inv(row_unit^2 * volume))
        return new(
            entities,
            weights,
            consistency,
            volume,
            stabilization,
            lumped,
            diagonal,
            rows,
            factors,
        )
    end
end

struct _AdaptiveYeeFormHodge
    blocks::Vector{_AdaptiveYeeHodgeBlock}
    directions::Vector{Int}
    measures::Vector{_CompositeQ}
    diagonal::Vector{_CompositeQ}
    scales::Union{Nothing,Vector{_CompositeQ}}
    lumped::Bool
    diagonal_integers::Tuple{Vector{BigInt},BigInt}
    factors::Tuple{Matrix{BigInt},BigInt}

    function _AdaptiveYeeFormHodge(
        blocks::Vector{_AdaptiveYeeHodgeBlock},
        directions::Vector{Int},
        measures::Vector{_CompositeQ},
        diagonal::Vector{_CompositeQ},
        scales::Union{Nothing,Vector{_CompositeQ}},
        lumped::Bool,
    )
        integers, factors = _common_integers(diagonal), _ayh_factors(blocks, scales)
        return new(blocks, directions, measures, diagonal, scales, lumped, integers, factors)
    end
end

# The mass matrix of one leaf, also as integers over `unit`.
struct _AdaptiveYeeFanBlock
    entities::Vector{Int}
    matrix::Matrix{_CompositeQ}
    integers::Matrix{BigInt}
    unit::BigInt

    function _AdaptiveYeeFanBlock(entities::Vector{Int}, matrix::Matrix{_CompositeQ})
        integers, unit = _common_integers(matrix)
        return new(entities, matrix, integers, unit)
    end
end

struct _AdaptiveYeeFanForm
    geometry::_AdaptiveYeeFormHodge
    blocks::Vector{_AdaptiveYeeFanBlock}
    diagonal::Vector{_CompositeQ}
    comparison::Vector{_CompositeQ}
    scales::_AdaptiveYeeConstitutiveProfile

    function _AdaptiveYeeFanForm(
        geometry::_AdaptiveYeeFormHodge,
        blocks::Vector{_AdaptiveYeeFanBlock},
        diagonal::Vector{_CompositeQ},
        comparison::Vector{_CompositeQ},
        scales::_AdaptiveYeeConstitutiveProfile,
    )
        return new(geometry, blocks, diagonal, comparison, scales)
    end
end

const _AdaptiveYeeForm = Union{_AdaptiveYeeFormHodge,_AdaptiveYeeFanForm}

# Lifting blocks of the free electric mass matrix, built for the first nonzero load.
# Two racing builds store equal values.
mutable struct _AdaptiveYeeElectricBlocks
    @atomic value::Union{Nothing,Vector{_ExactLinearBlock}}

    _AdaptiveYeeElectricBlocks() = new(nothing)
end

struct _AdaptiveYeeHodge{F<:_AdaptiveYeeForm}
    electric::F
    magnetic::F
    free_edges::BitVector
    free_faces::BitVector
    free_vertices::BitVector
    electric_blocks::_AdaptiveYeeElectricBlocks

    function _AdaptiveYeeHodge(
        electric::F,
        magnetic::F,
        free_edges::BitVector,
        free_faces::BitVector,
        free_vertices::BitVector,
    ) where {F<:_AdaptiveYeeForm}
        blocks = _AdaptiveYeeElectricBlocks()
        return new{F}(electric, magnetic, free_edges, free_faces, free_vertices, blocks)
    end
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

function _ayh_edge_tree(topology, entities, vertices, indices, point)
    adjacency = [Pair{Int,Int}[] for _ in vertices]
    for (row, id) in enumerate(entities)
        tail, head = topology.edges[id].vertices
        i, j = indices[tail], indices[head]
        push!(adjacency[i], j => row)
        push!(adjacency[j], i => row)
    end
    parent = zeros(Int, length(vertices))
    parent_edge = zeros(Int, length(vertices))
    # Translated leaves have different global IDs, particularly across
    # a seam. Root the tree and visit neighbours in the leaf's own chart.
    root = 1
    if !topology.legacy_numbering
        positions = map(point, vertices)
        root = argmin(positions)
        for neighbours in adjacency
            sort!(neighbours; by = item -> positions[item.first])
        end
    end
    parent[root] = root
    order = Int[root]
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

# The four tiles of a split face share a normal trace. From each corner,
# send 3/32 of its face area to each adjacent midpoint, then 2/32 from
# each midpoint to the centre. Tangential circulations redistribute the
# load on the boundary and interior segments without changing this trace.
function _ayh_slab_rows(topology, entities, center, size, box, split)
    lower = map((x, h) -> x - h / 2, center, size)
    upper = map((x, h) -> x + h / 2, center, size)
    volume = prod(size)
    area = map(h -> volume / h, size)
    rows = _AdaptiveYeeVector[]
    for id in entities
        edge = topology.edges[id]
        d = edge.axis
        mid = map((l, u) -> (l + u) / 2, edge.lower, edge.upper)
        point = _ayt_chart(mid, lower, upper, box, topology.periodic_axes)
        u = map((x, c, h) -> 2 * (x - c) / h, point, center, size)
        row = fill(zero(_CompositeQ), 3)
        if all(k -> k == d || abs(u[k]) == 1, 1:3)
            row[d] = area[d] / 4
        end
        for f = 1:3
            f != d && abs(u[f]) == 1 && split[f, u[f] > 0 ? 2 : 1] || continue
            g = 6 - d - f
            abs(u[d]) == 1 // 2 ||
                throw(ArgumentError("adaptive Maxwell split face requires two half edges"))
            inner = iszero(u[g])
            row[f] -= u[f] * sign(u[d]) * area[f] * (inner ? 2 : 3) / 32
            row[d] += inner ? area[d] / 4 : -area[d] / 8
            row[g] += u[g] * sign(u[d]) * area[g] / 8
        end
        push!(rows, (row[1], row[2], row[3]))
    end
    return rows
end

function _ayh_electric_consistency(
    topology,
    entities,
    weights,
    desired,
    lengths,
    directions,
    center,
    size,
    box,
    split,
)
    rows = if split === nothing
        # Correct the difference between tensor lumping and the face trace
        # by flows on a spanning tree.
        [_ayh_direction(directions[id], weights[i] * lengths[id]) for (i, id) in enumerate(entities)]
    else
        _ayh_slab_rows(topology, entities, center, size, box, split)
    end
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
    split === nothing ||
        throw(ArgumentError("adaptive Maxwell split face has an inconsistent nodal trace"))
    lower = map((x, h) -> x - h / 2, center, size)
    upper = map((x, h) -> x + h / 2, center, size)
    point(v) = _ayt_chart(topology.vertices[v], lower, upper, box, topology.periodic_axes)
    parent, parent_edge, order = _ayh_edge_tree(topology, entities, vertices, indices, point)
    for index = length(order):-1:2
        i = order[index]
        row = parent_edge[i]
        edge = topology.edges[entities[row]]
        adjustment = edge.vertices[2] == vertices[i] ? residual[i] : map(-, residual[i])
        rows[row] = map(+, rows[row], adjustment)
        p = parent[i]
        residual[p] = map(+, residual[p], residual[i])
    end
    all(iszero, residual[first(order)]) ||
        throw(ArgumentError("adaptive vacuum electric trace has an unbalanced constant load"))
    return rows
end

function _ayh_block(entities, weights, consistency, volume, measures, directions, α)
    constant = fill(zero(_CompositeQ), 3, 3)
    reference = fill(zero(_CompositeQ), 3)
    corrections = _AdaptiveYeeVector[]
    for (id, weight, row) in zip(entities, weights, consistency)
        axis, measure = directions[id], measures[id]
        weight > 0 || throw(ArgumentError("adaptive vacuum Hodge requires positive local weights"))
        for d = 1:3
            constant[axis, d] += measure * row[d]
        end
        reference[axis] += weight * measure^2
        base = _ayh_direction(axis, weight * measure)
        correction =
            isone(α) ? map(-, row, base) : map((q, v) -> (1 + α) * q / 2 - α * v, row, base)
        push!(corrections, correction)
    end
    for i = 1:3, j = 1:3
        constant[i, j] == (i == j ? volume : zero(_CompositeQ)) ||
            throw(ArgumentError("adaptive vacuum Hodge constant consistency differs"))
    end
    all(==(volume), reference) ||
        throw(ArgumentError("adaptive vacuum Hodge lost its directional volume partition"))
    lumped = isone(α) && all(row -> all(iszero, row), corrections)
    diagonal = isone(α) ? weights : α .* weights
    return _AdaptiveYeeHodgeBlock(entities, diagonal, consistency, volume, lumped, corrections, α)
end

@inline _ayh_scale(weight, ::Nothing) = weight
@inline _ayh_scale(weight, scale) = scale * weight

# The two factors of every leaf in one column each, as integers over one unit.
_ayh_factors(blocks, scales) = _common_integers([
    _ayh_scale(block.factors[k], scales === nothing ? nothing : scales[leaf]) for k = 1:2,
    (leaf, block) in enumerate(blocks)
])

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
    inverse_permeability::Union{Nothing,Vector{_CompositeQ}};
    slab_moments::Bool = false,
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
    low, high = slab_moments ? extrema(first, topology.addresses) : (0, 0)
    for (cell, faces) in enumerate(topology.cell_faces)
        volume, center = topology.cell_volumes[cell], cell_centers[cell]
        α = one(_CompositeQ)
        split = nothing
        if slab_moments
            level = first(topology.addresses[cell])
            # (3α - 1) h² = h_max² + h_min² across every level.
            α = (1 + big(4)^(level - low) + 1 // big(4)^(high - level)) / 3
            split = falses(3, 2)
            for (id, sign) in faces
                axis = face_directions[id]
                if face_areas[id] * cell_sizes[cell][axis] < volume
                    split[axis, sign > 0 ? 2 : 1] = true
                end
            end
        end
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
            center,
            cell_sizes[cell],
            lengths,
            split,
        )
        # On a slab the diagonal should give each plane its own dual load.
        # At intersecting split faces that choice would leave a shared edge
        # with zero support, so use the positive tile weights on that leaf.
        if split !== nothing && count(any, eachrow(split)) == 1
            for (j, id) in enumerate(entities)
                edge_weights[j] = edge_rows[j][edge_directions[id]] / edge_lengths[id]
            end
        end
        push!(
            edge_blocks,
            _ayh_block(entities, edge_weights, edge_rows, volume, edge_lengths, edge_directions, α),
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
            _ayh_block(face_ids, face_weights, face_rows, volume, face_areas, face_directions, α),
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

function _ayh_add_leaf!(
    output,
    hodge::_AdaptiveYeeFormHodge,
    input,
    leaf,
    average,
    correction,
    scales = hodge.scales,
)
    block = hodge.blocks[leaf]
    scale = scales === nothing ? nothing : scales[leaf]
    scale !== nothing && iszero(scale) && return nothing
    if block.lumped
        for (id, weight) in zip(block.entities, block.weights)
            output[id] += _ayh_scale(weight * input[id], scale)
        end
        return nothing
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
    return nothing
end

# The product of the mass matrix with integers, as new integers over the returned unit.
function _ayh_products(hodge::_AdaptiveYeeFormHodge, values, scales = hodge.scales)
    if hodge.lumped && scales === hodge.scales
        integers, unit = hodge.diagonal_integers
        return map(*, integers, values), unit
    end
    mpz = Base.GMP.MPZ
    factors, unit = scales === hodge.scales ? hodge.factors : _ayh_factors(hodge.blocks, scales)
    totals = [BigInt(0) for _ in hodge.diagonal]
    sums, product = [BigInt(0) for _ = 1:3, _ = 1:2], BigInt(0)
    for (leaf, (; entities, diagonal, rows)) in enumerate(hodge.blocks)
        iszero(factors[1, leaf]) && continue
        for (id, weight) in zip(entities, diagonal)
            mpz.mul!(product, weight, values[id])
            mpz.mul!(product, factors[1, leaf])
            mpz.add!(totals[id], product)
        end
        for side in axes(rows, 3), d = 1:3
            total = mpz.set_si!(sums[d, side], 0)
            for (j, id) in enumerate(entities)
                iszero(rows[d, j, side]) && continue
                mpz.mul!(product, rows[d, j, side], values[id])
                mpz.add!(total, product)
            end
            mpz.mul!(total, factors[2, leaf])
        end
        for side in axes(rows, 3), (j, id) in enumerate(entities), d = 1:3
            iszero(rows[d, j, side]) && continue
            mpz.mul!(product, rows[d, j, side], sums[d, 3-side])
            mpz.add!(totals[id], product)
        end
    end
    return totals, unit
end

function _ayh_apply(hodge::_AdaptiveYeeForm, input, scales...)
    values, input_unit = _common_integers(input)
    totals, unit = _ayh_products(hodge, values, scales...)
    output_unit = unit * input_unit
    return map(total -> total // output_unit, totals)
end

# x' M x with one greatest common divisor.
function _ayh_square(hodge::_AdaptiveYeeForm, input)::_CompositeQ
    values, input_unit = _common_integers(input)
    totals, unit = _ayh_products(hodge, values)
    return _ayh_integer_dot(totals, values) // (unit * input_unit^2)
end

function _ayh_integer_dot(x, y)
    mpz = Base.GMP.MPZ
    total, product = BigInt(0), BigInt(0)
    for i in eachindex(x)
        mpz.mul!(product, x[i], y[i])
        mpz.add!(total, product)
    end
    return total
end

function _ayh_dot(x, y)::_CompositeQ
    (left, left_unit), (right, right_unit) = _common_integers(x), _common_integers(y)
    return _ayh_integer_dot(left, right) // (left_unit * right_unit)
end

# Exact local contributions to x' M x. The consistency term and the
# weighted residual are the two squares behind the global block apply.
function _ayh_leaf_square(hodge::_AdaptiveYeeFormHodge, input, leaf)
    block = hodge.blocks[leaf]
    value = if block.lumped
        sum(
            (weight * input[id]^2 for (id, weight) in zip(block.entities, block.weights));
            init = zero(_CompositeQ),
        )
    else
        average = ntuple(Val(3)) do d
            sum(
                (row[d] * input[id] for (id, row) in zip(block.entities, block.consistency));
                init = zero(_CompositeQ),
            ) / block.volume
        end
        projected = block.volume * sum(abs2, average)
        for (id, weight) in zip(block.entities, block.weights)
            residual = input[id] - hodge.measures[id] * average[hodge.directions[id]]
            projected += weight * residual^2
        end
        projected
    end
    scale = hodge.scales === nothing ? nothing : hodge.scales[leaf]
    return _ayh_scale(value, scale)
end

function _ayh_leaf_square(hodge::_AdaptiveYeeFanForm, input, leaf)
    block = hodge.blocks[leaf]
    value = zero(_CompositeQ)
    for (j, id) in enumerate(block.entities)
        x = input[id]
        value += block.matrix[j, j] * x^2
        for i = 1:(j-1)
            value += 2 * block.matrix[i, j] * input[block.entities[i]] * x
        end
    end
    return value
end

function _ayh_upper_bound(hodge::_AdaptiveYeeFormHodge)
    bound = one(_CompositeQ)
    for block in hodge.blocks
        block.lumped && continue
        gamma = sum(
            i -> sum(abs2, block.consistency[i]) / (block.volume * block.weights[i]),
            eachindex(block.weights);
            init = zero(_CompositeQ),
        )
        # R' D R = α V I. Bound the residual with the sum of two squares.
        bound = max(bound, 2 + (1 + 2 * block.stabilization) * gamma)
    end
    return bound
end

_ayh_geometry(form::_AdaptiveYeeFormHodge) = form
_ayh_geometry(form::_AdaptiveYeeFanForm) = form.geometry

# Specialize the optional material lookup outside the block generator.
@inline _ayh_leaf_scale(::Nothing, i) = nothing
@inline _ayh_leaf_scale(scales::Vector{_CompositeQ}, i) = scales[i]

function _ayh_cfl_electric(form::_AdaptiveYeeFormHodge)
    form.lumped && return (form.diagonal, 1)
    all(b -> b.stabilization <= 1, form.blocks) && return (form.diagonal, 2)
    # M ≥ D/(1+α) ≥ D/(2 max(1,α)) by the weighted triangle inequality.
    scales = [
        _ayh_scale(inv(max(1, b.stabilization)), _ayh_leaf_scale(form.scales, i)) for
        (i, b) in enumerate(form.blocks)
    ]
    return _ayh_reference_diagonal(form.blocks, length(form.diagonal), scales), 2
end
_ayh_cfl_electric(form::_AdaptiveYeeFanForm) = (form.comparison, 1)
_ayh_cfl_magnetic(form::_AdaptiveYeeFormHodge) = (form.diagonal, _ayh_upper_bound(form))
_ayh_cfl_magnetic(form::_AdaptiveYeeFanForm) = (form.comparison, 1)

_ayh_leaf_axes(::Nothing, cell) = (one(_CompositeQ), one(_CompositeQ), one(_CompositeQ))
_ayh_leaf_axes(scales::Vector{_CompositeQ}, cell) = (scales[cell], scales[cell], scales[cell])
_ayh_leaf_axes(scales::Vector{_AdaptiveYeeVector}, cell) = scales[cell]

_ayh_fan_rows(tet, ::Val{:electric}) = tet.edges
_ayh_fan_rows(tet, ::Val{:magnetic}) = tet.magnetic

# At a tetrahedron vertex a, the lifted Whitney edge shape for (i,j)
# is grad(lambda_j) at i, -grad(lambda_i) at j and zero elsewhere.
function _ayh_fan_samples!(samples, tet, entities, ::Val{:electric})
    gradients = _ayc_gradients(tet)
    for ((i, j), row) in zip(_AYC_TETRA_EDGES, tet.edges), (edge, weight) in row
        column = searchsortedfirst(entities, edge)
        for direction = 1:3
            samples[direction, i, column] += weight * gradients[j][direction]
            samples[direction, j, column] -= weight * gradients[i][direction]
        end
    end
    return nothing
end

# A unit outward RT flux in the triangle opposite i contributes
# (x-p_i)/(3V). The fan provides its signed lift from physical tile fluxes.
function _ayh_fan_samples!(samples, tet, entities, ::Val{:magnetic})
    denominator = 3 * tet.volume
    for (i, row) in enumerate(tet.magnetic), (face, weight) in row
        column = searchsortedfirst(entities, face)
        coefficient = weight / denominator
        for vertex = 1:4, direction = 1:3
            samples[direction, vertex, column] +=
                coefficient * (tet.points[vertex][direction] - tet.points[i][direction])
        end
    end
    return nothing
end

# The vertex samples of the shapes that do not vanish in one tetrahedron, as integers over
# `unit`. `entities` holds their edges or faces in ascending order.
function _ayh_fan_part(tet, degree)
    entities = sort!(unique!([id for row in _ayh_fan_rows(tet, degree) for (id, _) in row]))
    samples = fill(zero(_CompositeQ), 3, 4, length(entities))
    _ayh_fan_samples!(samples, tet, entities, degree)
    integers, unit = _common_integers(samples)
    return (; entities, samples = integers, unit)
end

# The lower triangle of the exact mass matrix of one leaf over its sorted `entities`. The
# sums run over integers, which need no greatest common divisors.
function _ayh_fan_gram(fan, entities, coefficients, degree)
    mpz = Base.GMP.MPZ
    parts = map(tet -> _ayh_fan_part(tet, degree), fan)
    factors, unit = _common_integers([
        (fan[p].volume * value) / (20 * parts[p].unit^2) for value in coefficients,
        p in eachindex(parts)
    ])
    totals = [BigInt(0) for _ in entities, _ in entities]
    paired, product = BigInt(0), BigInt(0)
    for (p, part) in enumerate(parts)
        samples = part.samples
        sums = [sum(v -> samples[d, v, j], 1:4) for d = 1:3, j in axes(samples, 3)]
        places = map(id -> searchsortedfirst(entities, id), part.entities)
        for j in eachindex(places), i = j:length(places)
            total = totals[places[i], places[j]]
            for d = 1:3
                mpz.mul!(paired, sums[d, i], sums[d, j])
                for vertex = 1:4
                    mpz.mul!(product, samples[d, vertex, i], samples[d, vertex, j])
                    mpz.add!(paired, product)
                end
                mpz.mul!(paired, factors[d, p])
                mpz.add!(total, paired)
            end
        end
    end
    return map(total -> total // unit, totals)
end

function _ayh_fan_trace_bound!(comparison, geometry, tet, coefficients, ::Val{:electric})
    edge, sign = only(tet.edges[1])
    abs(sign) == 1 || throw(ArgumentError("adaptive Yee fan has an invalid physical edge trace"))
    direction = geometry.directions[edge]
    edge_length = geometry.measures[edge]
    # Each fan tetrahedron has one physical edge. Its endpoint electric
    # samples bound the squared tangential integral by L^2/2 times the
    # sum of their squares. The Gram moment bounds each such square by
    # its directional coefficient times V/20.
    comparison[edge] += tet.volume * coefficients[direction] / (10 * edge_length^2)
    return nothing
end

_ayh_fan_trace_bound!(comparison, geometry, tet, coefficients, ::Val{:magnetic}) = nothing

_ayh_fan_row_bound!(comparison, entities, matrix, ::Val{:electric}) = nothing

function _ayh_fan_row_bound!(comparison, entities, matrix, ::Val{:magnetic})
    for (i, face) in enumerate(entities)
        comparison[face] += sum(j -> abs(matrix[i, j]), axes(matrix, 2))
    end
    return nothing
end

function _ayh_fan_check_constants(geometry, entities, matrix, coefficients, volume)
    moments = fill(zero(_CompositeQ), 3, 3)
    for (j, right) in enumerate(entities), (i, left) in enumerate(entities)
        d, e = geometry.directions[left], geometry.directions[right]
        moments[d, e] += geometry.measures[left] * geometry.measures[right] * matrix[i, j]
    end
    for e = 1:3, d = 1:3
        expected = d == e ? volume * coefficients[d] : zero(_CompositeQ)
        moments[d, e] == expected ||
            throw(ArgumentError("adaptive Yee fan Hodge does not pair constant fields exactly"))
    end
    return nothing
end

function _ayh_fan_form(
    geometry::_AdaptiveYeeFormHodge,
    tetrahedra,
    scales::_AdaptiveYeeConstitutiveProfile,
    degree::Val,
)
    diagonal = fill(zero(_CompositeQ), length(geometry.diagonal))
    comparison = copy(diagonal)
    blocks = _AdaptiveYeeFanBlock[]
    for (cell, fan) in enumerate(tetrahedra)
        entities = sort!(unique(geometry.blocks[cell].entities))
        count = length(entities)
        coefficients = _ayh_leaf_axes(scales, cell)
        matrix = _ayh_fan_gram(fan, entities, coefficients, degree)
        for tet in fan
            _ayh_fan_trace_bound!(comparison, geometry, tet, coefficients, degree)
        end
        for j = 1:count
            diagonal[entities[j]] += matrix[j, j]
            for i = j+1:count
                matrix[j, i] = matrix[i, j]
            end
        end
        _ayh_fan_check_constants(
            geometry,
            entities,
            matrix,
            coefficients,
            geometry.blocks[cell].volume,
        )
        _ayh_fan_row_bound!(comparison, entities, matrix, degree)
        push!(blocks, _AdaptiveYeeFanBlock(entities, matrix))
    end
    all(>(zero(_CompositeQ)), diagonal) && all(>(zero(_CompositeQ)), comparison) ||
        throw(ArgumentError("adaptive Yee fan Hodge has an entity without positive support"))
    return _AdaptiveYeeFanForm(geometry, blocks, diagonal, comparison, scales)
end

function _ayh_add_leaf!(output, hodge::_AdaptiveYeeFanForm, input, leaf, average, correction)
    block = hodge.blocks[leaf]
    for (j, source) in enumerate(block.entities)
        value = input[source]
        iszero(value) && continue
        for (i, target) in enumerate(block.entities)
            output[target] += block.matrix[i, j] * value
        end
    end
    return nothing
end

function _ayh_products(hodge::_AdaptiveYeeFanForm, values)
    mpz = Base.GMP.MPZ
    matrix_unit = mapreduce(block -> block.unit, lcm, hodge.blocks)
    totals = [BigInt(0) for _ in hodge.diagonal]
    row, product = BigInt(0), BigInt(0)
    for (; entities, integers, unit) in hodge.blocks
        factor = div(matrix_unit, unit)
        for (i, target) in enumerate(entities)
            mpz.set_si!(row, 0)
            for (j, source) in enumerate(entities)
                iszero(values[source]) && continue
                # The matrix is symmetric, and this order follows its storage.
                mpz.mul!(product, integers[j, i], values[source])
                mpz.add!(row, product)
            end
            mpz.mul!(row, factor)
            mpz.add!(totals[target], row)
        end
    end
    return totals, matrix_unit
end

# Symmetric local mass matrix of one leaf over `block.entities`.
function _ayh_leaf_matrix(form::_AdaptiveYeeFormHodge, leaf, scales)
    entities = form.blocks[leaf].entities
    z = zero(_CompositeQ)
    input = Dict{Int,_CompositeQ}(id => z for id in entities)
    average, correction = fill(z, 3), fill(z, 3)
    matrix = Matrix{_CompositeQ}(undef, length(entities), length(entities))
    for (j, source) in enumerate(entities)
        output = Dict{Int,_CompositeQ}(id => z for id in entities)
        input[source] = one(_CompositeQ)
        _ayh_add_leaf!(output, form, input, leaf, average, correction, scales)
        input[source] = z
        for (i, target) in enumerate(entities)
            matrix[i, j] = output[target]
        end
    end
    return matrix
end

_ayh_mass_rows(form::_AdaptiveYeeFanForm, free) =
    _ayh_assemble_rows(leaf -> form.blocks[leaf].matrix, form.blocks, free)
_ayh_mass_rows(form::_AdaptiveYeeFormHodge, free, scales = form.scales) =
    _ayh_assemble_rows(leaf -> _ayh_leaf_matrix(form, leaf, scales), form.blocks, free)

# Sparse rows of the assembled mass matrix. Constrained rows stay empty.
function _ayh_assemble_rows(leaf_matrix, blocks, free)
    rows = [Dict{Int,_CompositeQ}() for _ in eachindex(free)]
    for leaf in eachindex(blocks)
        entities = blocks[leaf].entities
        matrix = leaf_matrix(leaf)
        for (j, source) in enumerate(entities), (i, target) in enumerate(entities)
            free[source] && free[target] && !iszero(matrix[i, j]) || continue
            row = rows[target]
            row[source] = get(row, source, zero(_CompositeQ)) + matrix[i, j]
        end
    end
    return rows
end

_ayh_is_lumped(form::_AdaptiveYeeFormHodge) = form.lumped
_ayh_is_lumped(::_AdaptiveYeeFanForm) = false

function _ayh_lumped_inverse(diagonal, free, rhs)
    return [free[i] ? rhs[i] / diagonal[i] : zero(_CompositeQ) for i in eachindex(rhs)]
end

# Exact electric solve on the free edges. Constrained entries are zero.
function _ayh_inverse(hodge::_AdaptiveYeeHodge, rhs)
    axes(rhs) == axes(hodge.free_edges) ||
        throw(DimensionMismatch("adaptive Yee electric load must have one value per edge"))
    form = hodge.electric
    _ayh_is_lumped(form) && return _ayh_lumped_inverse(form.diagonal, hodge.free_edges, rhs)
    # The free mass is positive definite. A zero load has a unique zero
    # solution, even before the first assembly and factorization.
    if rhs isa Vector{_CompositeQ} && all(iszero, rhs)
        return fill(zero(_CompositeQ), length(rhs))
    end
    blocks = @atomic hodge.electric_blocks.value
    if blocks === nothing
        blocks = _exact_linear_blocks(_ayh_mass_rows(form, hodge.free_edges))
        @atomic hodge.electric_blocks.value = blocks
    end
    return _exact_linear_solve(blocks, rhs)
end

# The same solve with other leaf coefficients, such as a conductive midpoint.
function _ayh_inverse(form::_AdaptiveYeeFormHodge, free, rhs, scales)
    if form.lumped
        diagonal = _ayh_reference_diagonal(form.blocks, length(form.diagonal), scales)
        return _ayh_lumped_inverse(diagonal, free, rhs)
    end
    return _exact_linear_solve(_exact_linear_blocks(_ayh_mass_rows(form, free, scales)), rhs)
end
