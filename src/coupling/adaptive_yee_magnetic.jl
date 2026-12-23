const _AYC_TRIANGLE_EDGES = ((4, 6, 5), (2, 6, 3), (1, 5, 3), (1, 4, 2))

function _ayc_face_area(face)
    a, b = mod1(face.axis + 1, 3), mod1(face.axis + 2, 3)
    return (face.upper[a] - face.lower[a]) * (face.upper[b] - face.lower[b])
end

function _ayc_triangle_fraction(face, edge)
    d = edge.axis
    # Two fan triangles share each parallel side pair. Their height is
    # half the transverse tile width.
    return (edge.upper[d] - edge.lower[d]) / (4 * (face.upper[d] - face.lower[d]))
end

function _ayc_rotation_moment(topology, point, chain)
    moment = fill(zero(_CompositeQ), 3)
    for (id, weight) in chain
        iszero(weight) && continue
        tail, head = topology.edges[id].vertices
        area = _ayc_cross(point(tail), point(head))
        for d = 1:3
            moment[d] += weight * area[d] / 2
        end
    end
    return (moment[1], moment[2], moment[3])
end

function _ayc_match_rotation!(chain, topology, point, from, to, reference_faces)
    target = map(value -> value / 2, _ayc_cross(from, to))
    defect = map(-, target, _ayc_rotation_moment(topology, point, chain))
    # Adding a closed physical face cycle changes only its oriented area
    # moment. It leaves the nodal boundary of the virtual edge untouched.
    remaining = defect
    for face in reference_faces
        axis = face.axis
        correction = defect[axis] / _ayc_face_area(face)
        _ayc_add!(chain, face.edges, correction)
        remaining = Base.setindex(remaining, zero(_CompositeQ), axis)
    end
    all(iszero, remaining) ||
        throw(ArgumentError("adaptive Yee rotation moment has an unsupported normal component"))
    return nothing
end

function _ayc_dual_tree(adjacency)
    parent = zeros(Int, length(adjacency))
    labels = fill((0, 0), length(adjacency))
    parent[1] = 1
    order = Int[1]
    cursor = 1
    while cursor <= length(order)
        i = order[cursor]
        for (j, first, second) in adjacency[i]
            iszero(parent[j]) || continue
            parent[j], labels[j] = i, (first, second)
            push!(order, j)
        end
        cursor += 1
    end
    length(order) == length(adjacency) ||
        throw(ArgumentError("adaptive Yee fan has a disconnected dual graph"))
    return (; parent, labels, order)
end

function _ayc_axis_faces(topology::AdaptiveYeeTopology, faces::Vector{Pair{Int,Int}})
    return ntuple(3) do axis
        index = findfirst(side -> topology.faces[side.first].axis == axis, faces)
        index === nothing &&
            throw(ArgumentError("adaptive Yee leaf has no face in an axis direction"))
        return topology.faces[faces[index].first]
    end
end

function _ayc_leaf_faces(topology::AdaptiveYeeTopology, faces::Vector{Pair{Int,Int}})
    incidence = Dict{Int,Vector{Pair{Int,Int}}}()
    for (local_face, (id, sign)) in enumerate(faces),
        (edge, orientation) in topology.faces[id].edges

        push!(get!(() -> Pair{Int,Int}[], incidence, edge), local_face => sign * orientation)
    end
    adjacency = [NTuple{3,Int}[] for _ in faces]
    for (edge, incidents) in incidence
        length(incidents) == 2 && first(incidents).second == -last(incidents).second ||
            throw(ArgumentError("adaptive Yee leaf face graph has an open edge"))
        (i, sign_i), (j, sign_j) = incidents
        push!(adjacency[i], (j, edge, sign_i))
        push!(adjacency[j], (i, edge, sign_j))
    end
    foreach(sort!, adjacency)
    return (;
        faces,
        incidence,
        tree = _ayc_dual_tree(adjacency),
        reference_faces = _ayc_axis_faces(topology, faces),
    )
end

function _ayc_lift_cycle(graph, cycle)
    zero_q = zero(_CompositeQ)
    all(item -> iszero(item.second) || haskey(graph.incidence, item.first), cycle) ||
        throw(ArgumentError("adaptive Yee lifted edge cycle leaves its parent leaf"))
    weights = fill(zero_q, length(graph.faces))
    tree = graph.tree
    for i in tree.order[2:end]
        edge, sign = tree.labels[i]
        weights[i] = weights[tree.parent[i]] - sign * get(cycle, edge, zero_q)
    end
    for (edge, incidents) in graph.incidence
        (i, sign_i), (j, sign_j) = incidents
        sign_i * weights[i] + sign_j * weights[j] == get(cycle, edge, zero_q) ||
            throw(ArgumentError("adaptive Yee lifted edge cycle has no consistent face flux"))
    end
    return Pair{Int,_CompositeQ}[
        id => sign * weight for ((id, sign), weight) in zip(graph.faces, weights) if !iszero(weight)
    ]
end

function _ayc_triangle_cycle(edges, opposite, orientation)
    a, b, c = _AYC_TRIANGLE_EDGES[opposite]
    result = Dict{Int,_CompositeQ}()
    _ayc_add!(result, edges[a], orientation)
    _ayc_add!(result, edges[b], orientation)
    _ayc_add!(result, edges[c], -orientation)
    return result
end

function _ayc_magnetic_rows(topology, graph, edges, determinant, face_id, edge_id, face_sign)
    direction = determinant > 0 ? 1 : -1
    -direction == face_sign ||
        throw(ArgumentError("adaptive Yee fan outer triangle has the wrong orientation"))
    face = topology.faces[face_id]
    outward = face_sign * _ayc_triangle_fraction(face, topology.edges[edge_id])
    outside_cycle = _ayc_triangle_cycle(edges, 4, face_sign)
    expected = Dict{Int,_CompositeQ}(id => outward * sign for (id, sign) in face.edges)
    _ayc_row(outside_cycle) == _ayc_row(expected) ||
        throw(ArgumentError("adaptive Yee outer triangle does not commute with the tile curl"))
    interior = ntuple(3) do i
        cycle = _ayc_triangle_cycle(edges, i, isodd(i) ? direction : -direction)
        return _ayc_lift_cycle(graph, cycle)
    end
    return (interior..., Pair{Int,_CompositeQ}[face_id=>outward])
end

function _ayc_tet_dual_tree(tetrahedra, keys)
    triangles = Dict{NTuple{3,Int},Vector{NTuple{2,Int}}}()
    for (i, tet_keys) in enumerate(keys), (slot, key) in enumerate(tet_keys)
        push!(get!(() -> NTuple{2,Int}[], triangles, key), (i, slot))
    end
    adjacency = [NTuple{3,Int}[] for _ in tetrahedra]
    for pair in values(triangles)
        length(pair) == 2 ||
            throw(ArgumentError("adaptive Yee fan internal triangle lacks two owners"))
        (i, a), (j, b) = pair
        first_row = Dict{Int,_CompositeQ}(tetrahedra[i].magnetic[a])
        _ayc_add!(first_row, tetrahedra[j].magnetic[b], one(_CompositeQ))
        all(iszero, values(first_row)) ||
            throw(ArgumentError("adaptive Yee fan internal magnetic normals differ"))
        push!(adjacency[i], (j, b, a))
        push!(adjacency[j], (i, a, b))
    end
    foreach(sort!, adjacency)
    return _ayc_dual_tree(adjacency)
end

function _ayc_finish_magnetic!(topology, graph, tetrahedra, keys, volume)
    tree = _ayc_tet_dual_tree(tetrahedra, keys)
    zero_q = zero(_CompositeQ)
    residuals = fill(zero_q, length(tetrahedra))
    first_face, first_sign = first(graph.faces)
    # Differences between the two divergence maps must be a scalar multiple
    # of the parent divergence. Their correction therefore vanishes on curls.
    for (i, tet) in enumerate(tetrahedra)
        discrepancy = Dict{Int,_CompositeQ}()
        _ayc_add!(discrepancy, graph.faces, tet.volume / volume)
        for row in tet.magnetic
            _ayc_add!(discrepancy, row, -one(_CompositeQ))
        end
        factor = first_sign * get(discrepancy, first_face, zero_q)
        all(item -> get(discrepancy, item.first, zero_q) == factor * item.second, graph.faces) ||
            throw(ArgumentError("adaptive Yee tetra divergence cannot commute with the leaf curl"))
        residuals[i] = factor
    end
    for index = length(tree.order):-1:2
        i = tree.order[index]
        j = tree.parent[i]
        a, b = tree.labels[i]
        factor = residuals[i]
        if !iszero(factor)
            for (row, sign) in ((tetrahedra[i].magnetic[a], 1), (tetrahedra[j].magnetic[b], -1))
                weights = Dict{Int,_CompositeQ}(row)
                _ayc_add!(weights, graph.faces, sign * factor)
                append!(empty!(row), _ayc_row(weights))
            end
        end
        residuals[j] += factor
    end
    iszero(residuals[1]) || throw(ArgumentError("adaptive Yee magnetic fan net flux differs"))

    for tet in tetrahedra
        gradients = _ayc_gradients(tet)
        divergence = Dict{Int,_CompositeQ}()
        _ayc_add!(divergence, graph.faces, tet.volume / volume)
        for i = 1:4
            _ayc_add!(divergence, tet.magnetic[i], -one(_CompositeQ))
            normal = fill(zero_q, 3)
            for (id, coefficient) in tet.magnetic[i]
                face = topology.faces[id]
                normal[face.axis] += coefficient * _ayc_face_area(face)
            end
            all(d -> normal[d] == -3 * tet.volume * gradients[i][d], 1:3) ||
                throw(ArgumentError("adaptive Yee fan does not reproduce constant magnetic flux"))
        end
        all(iszero, values(divergence)) || throw(
            ArgumentError("adaptive Yee reconstructed divergence differs from the original leaf"),
        )
    end
    return nothing
end

function _ayc_magnetic(tet, point, face_fluxes)
    flux = map(row -> _ayt_incidence_sum(row, face_fluxes), tet.magnetic)
    return _ayc_magnetic_from_local_flux(tet, point, flux)
end

function _ayc_magnetic_from_local_flux(tet, point, flux)
    scale = tet.volume + tet.volume + tet.volume
    return ntuple(d -> _ayc_magnetic_numerator(tet, point, flux, d) / scale, Val(3))
end

@inline _ayc_magnetic_numerator(tet, point, flux, d) =
    sum(i -> flux[i] * (point[d] - tet.points[i][d]), 1:4)

function _ayc_clip_polygon!(out, polygon, tet, gradient, offset)
    empty!(out)
    isempty(polygon) && return out
    value(x) = offset + _ayc_dot(gradient, map(-, x, tet.points[1]))
    previous = last(polygon)
    a = value(previous)
    for point in polygon
        b = value(point)
        if (a < 0 < b) || (b < 0 < a)
            push!(out, _ayc_lerp(previous, point, a / (a - b)))
        end
        b >= 0 && push!(out, point)
        previous, a = point, b
    end
    return out
end

function _ayc_polygon_area(polygon, a, b)
    length(polygon) >= 3 || return zero(_CompositeQ)
    area = zero(_CompositeQ)
    left = last(polygon)
    for right in polygon
        area += left[a] * right[b] - left[b] * right[a]
        left = right
    end
    return area / 2
end

function _ayc_face_flux(coupling, values::NTuple{N}, face, domain) where {N}
    axis = face.axis
    a, b = mod1(axis + 1, 3), mod1(axis + 2, 3)
    lower, upper = face.lower, face.upper
    plane = lower[axis]
    rectangle = (lower, Base.setindex(lower, upper[a], a), upper, Base.setindex(lower, upper[b], b))
    # Prefer the positive-side trace, except at the upper box face. A
    # coplanar old interface therefore contributes from exactly one owner.
    upper_boundary = plane == domain[axis]
    area = zero(_CompositeQ)
    flux = fill(zero(_CompositeQ), N)
    polygon, scratch = _AdaptiveYeePoint[], _AdaptiveYeePoint[]
    for cell in _camr_query(coupling.mesh, lower, upper; closed = true)
        for tet in coupling.tetrahedra[cell]
            if upper_boundary
                any(point -> point[axis] < plane, tet.points) || continue
            else
                any(point -> point[axis] > plane, tet.points) || continue
            end
            append!(empty!(polygon), rectangle)
            for (i, gradient) in enumerate(_ayc_gradients(tet))
                _ayc_clip_polygon!(scratch, polygon, tet, gradient, Int(i == 1))
                polygon, scratch = scratch, polygon
                isempty(polygon) && break
            end
            measure = _ayc_polygon_area(polygon, a, b)
            iszero(measure) && continue
            measure > 0 || throw(ArgumentError("adaptive Yee face intersection lost orientation"))
            # The RT0 normal component is constant on this coordinate plane.
            area += measure
            scale = measure / (3 * tet.volume)
            for j in eachindex(values)
                normal = sum(
                    i ->
                        _ayt_incidence_sum(tet.magnetic[i], values[j]) *
                        (plane - tet.points[i][axis]),
                    1:4,
                )
                flux[j] += scale * normal
            end
        end
    end
    area == _ayc_face_area(face) ||
        throw(ArgumentError("adaptive Yee transfer does not cover its face exactly once"))
    return ntuple(i -> flux[i], Val(N))
end

# RT0 has constant divergence in each tetrahedron. The magnetic fan gives
# it the leaf's divergence divided by leaf volume in every tetrahedron.
function _ayc_verify_divergence_transfer(before, after, old_flux, new_flux)
    old_div = adaptive_yee_divergence(before.topology, old_flux)
    new_div = adaptive_yee_divergence(after.topology, new_flux)
    if all(iszero, old_div)
        all(iszero, new_div) ||
            throw(ArgumentError("adaptive Yee transfer did not preserve magnetic Gauss"))
        return nothing
    end
    old, new = before.mesh, after.mesh
    density = old_div ./ old.volumes
    for i in eachindex(new_div)
        lo, hi = new.lower[i], new.upper[i]
        expected = zero(_CompositeQ)
        for j in _camr_query(old, lo, hi)
            volume = prod(d -> min(hi[d], old.upper[j][d]) - max(lo[d], old.lower[j][d]), 1:3)
            expected += density[j] * volume
        end
        new_div[i] == expected ||
            throw(ArgumentError("adaptive Yee transfer changed the integrated magnetic divergence"))
    end
    return nothing
end

_ayc_entity_key(entity) = (entity.axis, entity.lower, entity.upper)

function _ayc_transfer_face_cochains(
    before::AdaptiveYeeCoupling,
    after::AdaptiveYeeCoupling,
    values::NTuple{N},
) where {N}
    old_faces = Dict(_ayc_entity_key(face) => i for (i, face) in enumerate(before.topology.faces))
    domain = map(_exact_rational, before.topology.L)
    return map(after.topology.faces) do face
        index = get(old_faces, _ayc_entity_key(face), 0)
        return iszero(index) ? _ayc_face_flux(before, values, face, domain) :
               map(value -> value[index], values)
    end
end

function _ayc_transfer_fields(
    before::AdaptiveYeeCoupling,
    after::AdaptiveYeeCoupling,
    electric::Vector{_CompositeQ},
    magnetic::Vector{_CompositeQ},
    curl::Vector{_CompositeQ},
)
    old_edges = Dict(_ayc_entity_key(edge) => i for (i, edge) in enumerate(before.topology.edges))
    e = map(after.topology.edges) do edge
        index = get(old_edges, _ayc_entity_key(edge), 0)
        return iszero(index) ? _ayc_edge_integral(before, electric, edge.lower, edge.upper) :
               electric[index]
    end
    split_flux = _ayc_transfer_face_cochains(before, after, (magnetic, curl))
    return e, map(first, split_flux), map(last, split_flux)
end

"""
    adaptive_yee_gather_magnetic(coupling, face_fluxes, point)
    adaptive_yee_gather_magnetic(coupling, face_fluxes, path::AdaptiveYeeTrajectory)

Evaluate the adaptive Raviart–Thomas magnetic field on the same fan as the
Whitney electric field. A path returns its exact Cartesian average, using
the same unwrapped trajectory and trace convention as the electric gather.
Shared tile normals and leaf-integrated divergence are retained. Coordinates
are canonical on periodic axes and interior on PEC.
"""
function adaptive_yee_gather_magnetic(
    coupling::AdaptiveYeeCoupling,
    face_fluxes::AbstractVector,
    point::NTuple{3,_AycScalar},
)
    all(isfinite, point) ||
        throw(ArgumentError("adaptive Yee magnetic gather coordinates must be finite"))
    values = _ayt_values(face_fluxes, length(coupling.topology.faces))
    exact = map(_exact_rational, point)
    tet, _ = _ayc_point_tetrahedron(coupling, exact)
    return _ayc_magnetic(tet, exact, values)
end

function adaptive_yee_gather_magnetic(
    coupling::AdaptiveYeeCoupling,
    face_fluxes::AbstractVector,
    path::AdaptiveYeeTrajectory,
)
    values = _ayt_values(face_fluxes, length(coupling.topology.faces))
    return _ayc_orbit_fields(coupling, nothing, values, path).magnetic
end
