# A leaf owner accumulates into its own support, including shared entities.
# An entity owner is the sole writer of its reduced row.
struct _AdaptiveMaxwellPartial
    slots::Dict{Int,Int}
    values::Vector{_CompositeQ}
    average::Vector{_CompositeQ}
    correction::Vector{_CompositeQ}
end

Base.getindex(partial::_AdaptiveMaxwellPartial, i::Int) = partial.values[partial.slots[i]]
Base.setindex!(partial::_AdaptiveMaxwellPartial, value, i::Int) =
    (partial.values[partial.slots[i]] = value)

struct _AdaptiveMaxwellOwnedForm
    rows::Vector{Vector{Int}}
    owners::Vector{Int}
    contributors::Vector{Vector{Tuple{Int,Int}}}
    partials::Vector{_AdaptiveMaxwellPartial}

    function _AdaptiveMaxwellOwnedForm(
        rows::Vector{Vector{Int}},
        owners::Vector{Int},
        contributors::Vector{Vector{Tuple{Int,Int}}},
        partials::Vector{_AdaptiveMaxwellPartial},
    )
        return new(rows, owners, contributors, partials)
    end
end

struct _AdaptiveMaxwellOwnedBand
    leaves::Vector{Vector{Int}}
    faces::Vector{Vector{Int}}
    slots::Vector{Vector{Int}}
    edge_rows::Vector{Vector{Tuple{Int,Vector{Pair{Int,Int}}}}}

    function _AdaptiveMaxwellOwnedBand(
        leaves::Vector{Vector{Int}},
        faces::Vector{Vector{Int}},
        slots::Vector{Vector{Int}},
        edge_rows::Vector{Vector{Tuple{Int,Vector{Pair{Int,Int}}}}},
    )
        return new(leaves, faces, slots, edge_rows)
    end
end

struct _AdaptiveMaxwellPartition{T}
    topology::AdaptiveYeeTopology{T}
    requested::Int
    leaf_costs::Union{Nothing,Vector{_CompositeQ}}
    leaves::Vector{Vector{Int}}
    electric::_AdaptiveMaxwellOwnedForm
    magnetic::_AdaptiveMaxwellOwnedForm
    vertices::Vector{Vector{Int}}
    vertex_edges::Vector{Vector{Pair{Int,Int}}}
    bands::Dict{Int,_AdaptiveMaxwellOwnedBand}
    dual::Vector{_CompositeQ}
    edge_halos::Vector{Vector{Int}}
    face_halos::Vector{Vector{Int}}

    function _AdaptiveMaxwellPartition(
        topology::AdaptiveYeeTopology{T},
        requested::Int,
        leaf_costs::Union{Nothing,Vector{_CompositeQ}},
        leaves::Vector{Vector{Int}},
        electric::_AdaptiveMaxwellOwnedForm,
        magnetic::_AdaptiveMaxwellOwnedForm,
        vertices::Vector{Vector{Int}},
        vertex_edges::Vector{Vector{Pair{Int,Int}}},
        bands::Dict{Int,_AdaptiveMaxwellOwnedBand},
        dual::Vector{_CompositeQ},
        edge_halos::Vector{Vector{Int}},
        face_halos::Vector{Vector{Int}},
    ) where {T}
        return new{T}(
            topology,
            requested,
            leaf_costs,
            leaves,
            electric,
            magnetic,
            vertices,
            vertex_edges,
            bands,
            dual,
            edge_halos,
            face_halos,
        )
    end
end

function _amrp_each_group(f, groups)
    if length(groups) == 1 || Threads.nthreads() == 1
        for i in eachindex(groups)
            f(i, groups[i])
        end
    else
        Threads.@threads for group in eachindex(groups)
            f(group, groups[group])
        end
    end
    return nothing
end

function _amrp_leaf_costs(input, count)
    input === nothing && return nothing
    input isa AbstractVector || throw(ArgumentError("adaptive Maxwell requires a leaf-cost vector"))
    values = _ayt_values(input, count)
    all(>=(zero(_CompositeQ)), values) ||
        throw(ArgumentError("adaptive Maxwell leaf costs must be nonnegative"))
    return deepcopy(collect(values))
end

function _amrp_leaf_order(topology)
    keys = map(topology.addresses) do (level, index)
        # Descending axis priority matches the ordinary Cartesian traversal.
        denominator = big(1) << level
        return ntuple(d -> (index[4-d] - 1) // denominator, 3)
    end
    return sortperm(keys)
end

function _amrp_groups(field, requested, costs)
    topology, hodge = field.topology, field._hodge
    order = _amrp_leaf_order(topology)
    count = min(requested, length(order))
    load = map(order) do i
        # Visit count of the scalar Hodge rows, or entries of a fan block.
        electric = hodge.electric.blocks[i]
        magnetic = hodge.magnetic.blocks[i]
        support = big(length(electric.entities)) + length(magnetic.entities)
        electric isa _AdaptiveYeeFanBlock && (support += length(electric.matrix))
        magnetic isa _AdaptiveYeeFanBlock && (support += length(magnetic.matrix))
        return support + (costs === nothing ? zero(_CompositeQ) : costs[i])
    end
    prefix = cumsum(load)
    groups = Vector{Vector{Int}}(undef, count)
    start = 1
    for group = 1:(count-1)
        goal = prefix[end] * group / count
        last_admitted = length(order) - (count - group)
        stop = clamp(searchsortedfirst(prefix, goal), start, last_admitted)
        if stop > start && abs(prefix[stop-1] - goal) <= abs(prefix[stop] - goal)
            stop -= 1
        end
        groups[group] = sort!(order[start:stop])
        start = stop + 1
    end
    groups[end] = sort!(order[start:end])
    return groups
end

function _amrp_owned_form(form, leaves)
    n = length(form.diagonal)
    rows = [Int[] for _ in leaves]
    owners = zeros(Int, n)
    contributors = [Tuple{Int,Int}[] for _ = 1:n]
    partials = _AdaptiveMaxwellPartial[]
    for (group, group_leaves) in enumerate(leaves)
        support = Set{Int}()
        for leaf in group_leaves
            union!(support, form.blocks[leaf].entities)
        end
        ids = sort!(collect(support))
        slots = Dict{Int,Int}(i => j for (j, i) in enumerate(ids))
        push!(
            partials,
            _AdaptiveMaxwellPartial(
                slots,
                zeros(_CompositeQ, length(ids)),
                zeros(_CompositeQ, 3),
                zeros(_CompositeQ, 3),
            ),
        )
        for (j, i) in enumerate(ids)
            push!(contributors[i], (group, j))
            if iszero(owners[i])
                push!(rows[group], i)
                owners[i] = group
            end
        end
    end
    all(!iszero, owners) || throw(ArgumentError("adaptive Maxwell cochain lacks a leaf owner"))
    return _AdaptiveMaxwellOwnedForm(rows, owners, contributors, partials)
end

function _amrp_incidence(topology, electric, magnetic, count)
    vertices = [Int[] for _ = 1:count]
    vertex_edges = [Pair{Int,Int}[] for _ in topology.vertices]
    edge_faces = [Pair{Int,Int}[] for _ in topology.edges]
    for (i, edge) in enumerate(topology.edges)
        tail, head = edge.vertices
        push!(vertex_edges[tail], i => 1)
        push!(vertex_edges[head], i => -1)
    end
    for (i, edges) in enumerate(vertex_edges)
        isempty(edges) && throw(ArgumentError("adaptive Maxwell vertex lacks an incident owner"))
        owner = minimum(pair -> electric.owners[pair.first], edges)
        push!(vertices[owner], i)
    end
    for (i, face) in enumerate(topology.faces), (edge, sign) in face.edges
        push!(edge_faces[edge], i => sign)
    end

    edge_halos, face_halos = [Int[] for _ = 1:count], [Int[] for _ = 1:count]
    for group = 1:count
        edges = Set(keys(electric.partials[group].slots))
        faces = Set(keys(magnetic.partials[group].slots))
        for i in magnetic.rows[group], (edge, _) in topology.faces[i].edges
            push!(edges, edge)
        end
        for i in electric.rows[group], (face, _) in edge_faces[i]
            push!(faces, face)
        end
        for i in vertices[group], (edge, _) in vertex_edges[i]
            push!(edges, edge)
        end
        edge_halos[group] = sort!([id for id in edges if electric.owners[id] != group])
        face_halos[group] = sort!([id for id in faces if magnetic.owners[id] != group])
    end
    return (; vertices, vertex_edges, edge_halos, face_halos)
end

function _amrp_bands(field, groups::Vector{Vector{Int}}, electric, magnetic)
    topology = field.topology
    levels = Dict{Int,Vector{Vector{Int}}}()
    for (group, leaves) in enumerate(groups), leaf in leaves
        level = topology.addresses[leaf][1]
        lanes = get!(() -> [Int[] for _ in groups], levels, level)
        push!(lanes[group], leaf)
    end
    bands = Dict{Int,_AdaptiveMaxwellOwnedBand}()
    for (level, leaves) in levels
        support = Set{Int}()
        for group in leaves, leaf in group
            union!(support, field._hodge.magnetic.blocks[leaf].entities)
        end
        faces = [Int[] for _ in groups]
        slots = [Int[] for _ in groups]
        terms = Dict{Int,Vector{Pair{Int,Int}}}()
        for f in sort!(collect(support))
            push!(faces[magnetic.owners[f]], f)
            for (group, slot) in magnetic.contributors[f]
                push!(slots[group], slot)
            end
            for (edge, sign) in topology.faces[f].edges
                field._hodge.free_edges[edge] || continue
                push!(get!(() -> Pair{Int,Int}[], terms, edge), f => sign)
            end
        end
        edge_rows = [Tuple{Int,Vector{Pair{Int,Int}}}[] for _ in groups]
        for edge in sort!(collect(keys(terms)))
            push!(edge_rows[electric.owners[edge]], (edge, terms[edge]))
        end
        bands[level] = _AdaptiveMaxwellOwnedBand(leaves, faces, slots, edge_rows)
    end
    return bands
end

function _amrp_partition(field, partitions, leaf_costs = nothing)
    partitions isa Bool &&
        throw(ArgumentError("adaptive Maxwell logical partitions must be a positive integer count"))
    count = _require_positive_intlike("adaptive Maxwell logical partitions", partitions)
    topology, hodge = field.topology, field._hodge
    costs = _amrp_leaf_costs(leaf_costs, length(topology.addresses))
    leaves = _amrp_groups(field, count, costs)
    electric, magnetic =
        _amrp_owned_form(hodge.electric, leaves), _amrp_owned_form(hodge.magnetic, leaves)
    incidence = _amrp_incidence(topology, electric, magnetic, length(leaves))
    bands = _amrp_bands(field, leaves, electric, magnetic)
    return _AdaptiveMaxwellPartition(
        topology,
        count,
        costs,
        leaves,
        electric,
        magnetic,
        incidence.vertices,
        incidence.vertex_edges,
        bands,
        zeros(_CompositeQ, length(topology.faces)),
        incidence.edge_halos,
        incidence.face_halos,
    )
end

function _amrp_apply(partition, owned, form, input)
    output = Vector{_CompositeQ}(undef, length(input))
    if form isa _AdaptiveYeeFormHodge && form.lumped
        _amrp_each_group(owned.rows) do _, rows
            for i in rows
                output[i] = form.diagonal[i] * input[i]
            end
        end
        return output
    end
    return _amrp_product!(output, owned, form, input, partition.leaves, owned.rows)
end

function _amrp_product!(output, owned, form, input, groups, rows, slots = nothing)
    # Each group has private overlap sums and constitutive scratch. Reads
    # from neighbouring shards are immutable until the complete product ends.
    _amrp_each_group(groups) do group, leaves
        partial = owned.partials[group]
        z = zero(_CompositeQ)
        if slots === nothing
            fill!(partial.values, z)
        else
            for j in slots[group]
                partial.values[j] = z
            end
        end
        for leaf in leaves
            _ayh_add_leaf!(partial, form, input, leaf, partial.average, partial.correction)
        end
    end
    _amrp_each_group(rows) do _, owned_rows
        for i in owned_rows
            output[i] = sum(owned.contributors[i]; init = zero(_CompositeQ)) do (group, j)
                owned.partials[group].values[j]
            end
        end
    end
    return output
end

function _amrp_inverse(partition, hodge, rhs)
    form, free = hodge.electric, hodge.free_edges
    if form isa _AdaptiveYeeFormHodge && form.lumped
        value = Vector{_CompositeQ}(undef, length(rhs))
        _amrp_each_group(partition.electric.rows) do _, rows
            for i in rows
                value[i] = free[i] ? rhs[i] / form.diagonal[i] : zero(_CompositeQ)
            end
        end
        return value
    end
    apply = input -> _amrp_apply(partition, partition.electric, form, input)
    return _ayh_positive_solve(apply, form.diagonal, free, rhs)
end

function _amrp_kick!(partition, field, displacement, b, band, h)
    layout = partition.bands[band.level]
    dual = _amrp_product!(
        partition.dual,
        partition.magnetic,
        field._hodge.magnetic,
        b,
        layout.leaves,
        layout.faces,
        layout.slots,
    )
    coefficient = h * field._speed_squared
    _amrp_each_group(layout.edge_rows) do _, rows
        for (i, faces) in rows
            displacement[i] += coefficient * _ayt_incidence_sum(faces, dual)
        end
    end
    return nothing
end

function _amrp_drift!(partition, field, displacement, b, h)
    electric = _amrp_inverse(partition, field._hodge, displacement)
    _amrp_each_group(partition.magnetic.rows) do _, rows
        for i in rows
            b[i] -= h * _ayt_incidence_sum(field.topology.faces[i].edges, electric)
        end
    end
    return nothing
end

function _amrp_current!(partition, free, displacement, impulse)
    _amrp_each_group(partition.electric.rows) do _, rows
        for i in rows
            free[i] && (displacement[i] -= impulse[i])
        end
    end
    return nothing
end

function _amrp_charge(partition, edge_values)
    charge = Vector{_CompositeQ}(undef, length(partition.vertex_edges))
    _amrp_each_group(partition.vertices) do _, rows
        for i in rows
            charge[i] = _ayt_incidence_sum(partition.vertex_edges[i], edge_values)
        end
    end
    return charge
end

function _amrp_source_transition(partition, topology, opening, current)
    current === nothing && return opening, nothing
    _ams_same_topology(topology, current.topology) ||
        throw(ArgumentError("adaptive Maxwell current belongs to a different topology"))
    after = copy(_ayt_values(current.charge_after, length(topology.vertices)))
    before = copy(_ayt_values(current.charge_before, length(topology.vertices)))
    impulse = copy(_ayt_values(current.impulse, length(topology.edges)))
    isequal(before, opening) ||
        throw(ArgumentError("adaptive Maxwell current starts at a different nodal charge"))
    divergence = _amrp_charge(partition, impulse)
    all(i -> after[i] + divergence[i] == before[i], eachindex(before)) ||
        throw(ArgumentError("adaptive Yee current does not close exact nodal continuity"))
    return after, impulse
end

function _amrp_admit_field(field, partition, e, b)
    hodge = field._hodge
    d = _amrp_apply(partition, partition.electric, hodge.electric, e)
    m = _amrp_apply(partition, partition.magnetic, hodge.magnetic, b)
    d == _ayh_apply(hodge.electric, e) &&
        m == _ayh_apply(hodge.magnetic, b) &&
        _amrp_charge(partition, d) == _amv_electric_charge(field, d) || throw(
        ArgumentError("adaptive Maxwell cochain owners disagree with the original field operators"),
    )
    return (_ayh_dot(e, d) + field._speed_squared * _ayh_dot(b, m)) / 2
end

function _amrp_diagnostics(plan)
    return (
        policy = :shared_memory_leaf_and_cochain_ownership_v1,
        requested = plan.requested,
        groups = [
            (
                leaves = length(plan.leaves[i]),
                electric_rows = length(plan.electric.rows[i]),
                magnetic_rows = length(plan.magnetic.rows[i]),
                charge_rows = length(plan.vertices[i]),
                electric_halo = length(plan.edge_halos[i]),
                magnetic_halo = length(plan.face_halos[i]),
            ) for i in eachindex(plan.leaves)
        ],
    )
end

_amrp_regrid(::Nothing, field, before, after) = nothing
function _amrp_regrid(plan::_AdaptiveMaxwellPartition, field, before, after)
    weights = plan.leaf_costs
    weights === nothing && return _amrp_partition(field, plan.requested)
    # Treat user-supplied cost as an extensive per-leaf quantity. Geometric
    # Hodge work is rebuilt on the destination rather than transferred.
    transferred = zeros(_CompositeQ, length(after.addresses))
    for i in eachindex(transferred)
        lo, hi = after.lower[i], after.upper[i]
        for j in _camr_query(before, lo, hi)
            overlap =
                prod(d -> min(hi[d], before.upper[j][d]) - max(lo[d], before.lower[j][d]), 1:3)
            overlap > 0 ||
                throw(ArgumentError("adaptive Maxwell partition transfer found empty leaf overlap"))
            transferred[i] += weights[j] * overlap / before.volumes[j]
        end
    end
    sum(transferred) == sum(weights) || throw(
        ArgumentError("adaptive Maxwell partition transfer changed the total supplied leaf cost"),
    )
    return _amrp_partition(field, plan.requested, transferred)
end
