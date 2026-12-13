function _tsm_convex_chain(points, indices)
    chain = Int[]
    for i in indices
        point = points[i]
        while length(chain) >= 2
            a, b = points[chain[end-1]], points[chain[end]]
            _tsm_cross(map(-, b, a), map(-, point, b)) >= 0 && break
            pop!(chain)
        end
        push!(chain, i)
    end
    return chain
end

function _tsm_import_triangles(points, input)
    triangles = NTuple{3,Int}[]
    edges = Dict{NTuple{2,Int},Int8}()
    seen = falses(length(points))
    sizehint!(triangles, length(input))
    for face in input
        face isa NTuple{3,Integer} && all(i -> !(i isa Bool) && 1 <= i <= length(points), face) ||
            throw(ArgumentError("solid toroidal triangles require three valid vertex indices"))
        nodes = map(Int, face)
        a, b, c = map(i -> points[i], nodes)
        area2 = _tsm_cross(map(-, b, a), map(-, c, a))
        iszero(area2) && throw(ArgumentError("solid toroidal import has a zero-area triangle"))
        area2 < 0 && (nodes = (nodes[1], nodes[3], nodes[2]))
        for j = 1:3
            u, v = nodes[j], nodes[mod1(j + 1, 3)]
            seen[u] = true
            edge = minmax(u, v)
            side = u < v ? Int8(1) : Int8(-1)
            old = get(edges, edge, nothing)
            if old === nothing
                edges[edge] = side
            elseif old == -side
                edges[edge] = 0
            else
                throw(
                    ArgumentError(
                        "solid toroidal import has an unpaired orientation or nonmanifold edge",
                    ),
                )
            end
        end
        push!(triangles, nodes)
    end
    all(seen) || throw(ArgumentError("solid toroidal import has an unused vertex"))
    return triangles, edges
end

function _tsm_import_wall(points, triangles, edges)
    order = sortperm(points)
    lower = _tsm_convex_chain(points, order)
    upper = _tsm_convex_chain(points, Iterators.reverse(order))
    wall = vcat(view(lower, 1:(length(lower)-1)), view(upper, 1:(length(upper)-1)))
    length(wall) >= 3 &&
        length(Set(wall)) == length(wall) &&
        count(side -> !iszero(side), values(edges)) == length(wall) &&
        length(points) - length(edges) + length(triangles) == 1 ||
        throw(ArgumentError("solid toroidal import must tile one convex meridian disk"))
    for i in eachindex(wall)
        u, v = wall[i], wall[mod1(i + 1, length(wall))]
        side = u < v ? Int8(1) : Int8(-1)
        get(edges, minmax(u, v), Int8(0)) == side || throw(
            ArgumentError("solid toroidal import boundary must follow its complete convex hull"),
        )
    end
    # Every positive triangle contributes one to the winding count in its
    # interior. Paired interior edges cancel, leaving the single oriented
    # convex hull. A point off all edges therefore has one triangle inside
    # the wall and zero outside, excluding positive-area overlap and holes.
    return wall
end

function _tsm_element_box(element, points)
    a, b, c = map(i -> points[i], element.nodes)
    return (
        min(a[1], b[1], c[1]),
        max(a[1], b[1], c[1]),
        min(a[2], b[2], c[2]),
        max(a[2], b[2], c[2]),
    )
end

function _tsm_build_tree!(tree, order, boxes, centers, indices)
    bounds = boxes[order[first(indices)]]
    for pos = (first(indices)+1):last(indices)
        box = boxes[order[pos]]
        bounds = (
            min(bounds[1], box[1]),
            max(bounds[2], box[2]),
            min(bounds[3], box[3]),
            max(bounds[4], box[4]),
        )
    end
    node = length(tree) + 1
    push!(tree, (bounds = bounds, children = (0, 0), elements = indices))
    # A short leaf avoids building a tree node for every individual triangle.
    length(indices) <= 8 && return node
    coordinate = bounds[2] - bounds[1] >= bounds[4] - bounds[3] ? 1 : 2
    sort!(view(order, indices); by = i -> (centers[i][coordinate], i))
    mid = first(indices) + (length(indices) >>> 1)
    left = _tsm_build_tree!(tree, order, boxes, centers, first(indices):(mid-1))
    right = _tsm_build_tree!(tree, order, boxes, centers, mid:last(indices))
    tree[node] = (bounds = bounds, children = (left, right), elements = indices)
    return node
end

function _tsm_import_planes(points, free, count)
    representatives = Dict{NTuple{3,_CompositeQ},Int}()
    return map(1:count) do face
        a, b = points[free+face], points[free+mod1(face + 1, count)]
        nr, nz = b[2] - a[2], a[1] - b[1]
        scale = iszero(nr) ? abs(nz) : abs(nr)
        plane = (nr / scale, nz / scale, (nr * a[1] + nz * a[2]) / scale)
        return get!(representatives, plane, face)
    end
end

function _tsm_import_search(input_vertex, elements, points, wall_count)
    axis_elements = findall(e -> first(e.nodes) == 1, elements)
    wall_plane = _tsm_import_planes(points, length(points) - wall_count, wall_count)
    order = collect(eachindex(elements))
    boxes = map(e -> _tsm_element_box(e, points), elements)
    centers = map(box -> (box[1] + box[2], box[3] + box[4]), boxes)
    tree = _TSMSearchNode[]
    _tsm_build_tree!(tree, order, boxes, centers, 1:length(order))
    return _TSMImported(input_vertex, axis_elements, wall_plane, order, tree)
end

function ToroidalSolidGrid(
    vertices::AbstractVector,
    input_triangles::AbstractVector;
    R0,
    Z0 = 0,
    T::Type = Float64,
)
    T in (Float32, Float64) ||
        throw(ArgumentError("solid toroidal grid requires Float32 or Float64"))
    _mixed_mode(T)
    Base.require_one_based_indexing(vertices, input_triangles)
    length(vertices) >= 4 && !isempty(input_triangles) ||
        throw(ArgumentError("solid toroidal import requires a wall and an interior axis vertex"))
    major = _tah_initial_scalar("solid toroidal major radius", R0, T; positive = true)
    height = _tah_initial_scalar("solid toroidal axis height", Z0, T)
    Q = _exact_rational
    axis = (Q(major), Q(height))
    points = _SolidMeridianPoint[]
    sizehint!(points, length(vertices))
    for vertex in vertices
        vertex isa NTuple{2,Real} ||
            throw(ArgumentError("solid toroidal vertices require physical (R,Z) pairs"))
        r = _tah_initial_scalar("solid toroidal vertex radius", vertex[1], T; positive = true)
        z = _tah_initial_scalar("solid toroidal vertex height", vertex[2], T)
        push!(points, (Q(r) - axis[1], Q(z) - axis[2]))
    end
    length(Set(points)) == length(points) ||
        throw(ArgumentError("solid toroidal import contains duplicate represented vertices"))
    triangles, edges = _tsm_import_triangles(points, input_triangles)
    wall = _tsm_import_wall(points, triangles, edges)
    center = findfirst(p -> all(iszero, p), points)
    center === nothing && throw(ArgumentError("solid toroidal axis must be a supplied vertex"))
    !(center in wall) ||
        throw(ArgumentError("solid toroidal axis must be a supplied strict-interior vertex"))

    on_wall = falses(length(points))
    on_wall[wall] .= true
    input_vertex = Int[center]
    append!(input_vertex, (i for i in eachindex(points) if i != center && !on_wall[i]))
    append!(input_vertex, wall)
    canonical = invperm(input_vertex)
    meridian = points[input_vertex]
    tau = Q(T(2pi))
    elements = map(triangles) do nodes
        ids = map(i -> canonical[i], nodes)
        # The cold quadrature reserves an explicit marker at node 1.
        axis_index = findfirst(isone, ids)
        ordered =
            axis_index === nothing ? ids : ntuple(j -> ids[mod1(axis_index + j - 1, 3)], Val(3))
        _tsm_element(meridian, ordered, axis[1], tau)
    end
    imported = _tsm_import_search(input_vertex, elements, meridian, length(wall))
    extent = maximum(p -> max(abs(p[1]), abs(p[2])), meridian)
    minor = _tah_round(T, extent, "solid toroidal imported chart extent"; preserve_nonzero = true)
    return _tsm_finish_grid(major, minor, height, 0, length(wall), meridian, elements, imported)
end

function _tsm_query_tree(mesh, imported, node_index, point)
    node = imported.tree[node_index]
    lo_r, hi_r, lo_z, hi_z = node.bounds
    lo_r <= point[1] <= hi_r && lo_z <= point[2] <= hi_z || return nothing
    left, right = node.children
    if iszero(left)
        hit = nothing
        for pos in node.elements
            i = imported.order[pos]
            shape = _tsm_barycentric(mesh, mesh._elements[i], point)
            all(>=(0), shape) || continue
            all(>(0), shape) && return (i, shape)
            if hit === nothing || i < hit[1]
                hit = (i, shape)
            end
        end
        return hit
    end
    a = _tsm_query_tree(mesh, imported, left, point)
    a !== nothing && all(>(0), a[2]) && return a
    b = _tsm_query_tree(mesh, imported, right, point)
    a === nothing && return b
    return b === nothing || a[1] < b[1] ? a : b
end

function _tsm_locate_imported(mesh, imported, point)
    result = _tsm_query_tree(mesh, imported, 1, point)
    result === nothing &&
        throw(ArgumentError("particle is outside the imported solid toroidal polygon"))
    return result
end
