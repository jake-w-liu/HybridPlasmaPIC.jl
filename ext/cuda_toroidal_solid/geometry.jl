struct _CSTTriangle
    nodes::NTuple{3,Int32}
    g2::NTuple{2,Float64}
    g3::NTuple{2,Float64}
end

struct _CSTBox
    bounds::NTuple{4,Float64}
    escape::Int32
    start::Int32
    stop::Int32
end

function _cst_native(x, name)
    value = _CH._tah_round(Float64, x, name; preserve_nonzero = true)
    _ch_supported(value) || throw(ArgumentError("$name requires normal or zero Float64"))
    return value
end

function _cst_coefficient_interval(x)
    Q = _CH._exact_rational
    f = _cst_native(x, "CUDA solid torus P1 coefficient")
    return (Q(f) > x ? prevfloat(f) : f, Q(f) < x ? nextfloat(f) : f)
end

function _cst_native_geometry(mesh, epsilon, max_free)
    Q = _CH._exact_rational
    nv, ne = length(mesh._meridian), length(mesh._elements)
    1 <= mesh.free <= max_free && nv <= _CH_INDEX_LIMIT && ne <= _CH_INDEX_LIMIT ÷ 3 ||
        throw(ArgumentError("CUDA solid torus mesh exceeds the dense or device index domain"))
    length(mesh._meridian) == mesh.free + mesh.poloidal_cells ||
        throw(ArgumentError("CUDA solid torus mesh wall inventory differs"))

    points = [
        map(x -> _cst_native(x, "CUDA solid torus chart vertex"), point) for point in mesh._meridian
    ]
    exact = [map(Q, p) for p in points]
    all(p -> Q(mesh.R0) + p[1] > 0, exact) && allunique(exact) ||
        throw(ArgumentError("CUDA solid torus vertex materialization degenerates its chart"))
    input = [cell.nodes for cell in mesh._elements]
    triangles, edges = _CH._tsm_import_triangles(exact, input)
    triangles == input ||
        throw(ArgumentError("CUDA solid torus vertex materialization changes triangle orientation"))
    wall = _CH._tsm_import_wall(exact, triangles, edges)
    first_wall = findfirst(==(mesh.free + 1), wall)
    length(wall) == mesh.poloidal_cells &&
        first_wall !== nothing &&
        all(j -> wall[mod1(first_wall + j - 1, length(wall))] == mesh.free + j, 1:length(wall)) ||
        throw(ArgumentError("CUDA solid torus vertex materialization changes the convex wall"))
    tau = Q(Float64(2pi))
    elements = [_CH._tsm_element(exact, nodes, Q(mesh.R0), tau) for nodes in triangles]
    records = map(elements) do e
        native_gradient(g) = map(x -> _cst_native(x, "CUDA solid torus P1 gradient"), g)
        _CSTTriangle(
            map(Int32, e.nodes),
            native_gradient(e.gradient[2]),
            native_gradient(e.gradient[3]),
        )
    end

    # Flatten the existing median-split search in preorder. Escape indices
    # skip the complete subtree, so threads need no traversal stack.
    search = _CH._tsm_import_search(collect(eachindex(points)), elements, exact, length(wall))
    length(search.tree) < typemax(Int32) ||
        throw(ArgumentError("CUDA solid torus search tree exceeds its device index range"))
    boxes = Vector{_CSTBox}(undef, length(search.tree))
    function flatten(i, escape)
        node = search.tree[i]
        left, right = node.children
        bounds = map(Float64, node.bounds)
        leaf = iszero(left)
        start = leaf ? first(node.elements) : 0
        stop = leaf ? last(node.elements) : 0
        boxes[i] = _CSTBox(bounds, Int32(escape), Int32(start), Int32(stop))
        if !leaf
            flatten(left, right)
            flatten(right, escape)
        end
        return nothing
    end
    flatten(1, length(boxes) + 1)
    incidence = [Int32[] for _ = 1:nv]
    for (i, e) in enumerate(elements), (j, node) in enumerate(e.nodes)
        push!(incidence[node], Int32(3(i - 1) + j))
    end
    offsets = Int32[1]
    adjacency = Int32[]
    for row in incidence
        append!(adjacency, row)
        push!(offsets, Int32(length(adjacency) + 1))
    end

    free = mesh.free
    matrix = zeros(_CH._CompositeQ, free, free)
    for e in elements, (i, a) in enumerate(e.nodes), (j, b) in enumerate(e.nodes)
        a <= free && b <= free || continue
        matrix[a, b] += epsilon * e.volume * _CH._tsm_dot(e.gradient[i], e.gradient[j])
    end
    represented = map(x -> _cst_native(x, "CUDA solid torus P1 matrix"), matrix)
    factor = _CH.cholesky(_CH.Symmetric(represented))
    inverse = Matrix(inv(factor))
    all(_ch_supported, inverse) ||
        throw(ArgumentError("CUDA solid torus cached inverse is outside the native range"))
    enclosures = map(_cst_coefficient_interval, matrix)
    low, high = map(first, enclosures), map(last, enclosures)
    all(a -> all(isfinite, a), (low, high)) ||
        throw(ArgumentError("CUDA solid torus coefficient enclosures are not finite"))

    axis_elements = filter(i -> 1 in elements[i].nodes, eachindex(elements))
    volume = sum(i -> elements[i].volume, axis_elements)
    gx, gz = zeros(_CH._CompositeQ, nv), zeros(_CH._CompositeQ, nv)
    for i in axis_elements
        e = elements[i]
        for (j, node) in enumerate(e.nodes)
            gx[node] += e.volume * e.gradient[j][1] / volume
            gz[node] += e.volume * e.gradient[j][2] / volume
        end
    end
    axis = [
        (
            Int32(i),
            _cst_native(gx[i], "CUDA solid torus axis gradient"),
            _cst_native(gz[i], "CUDA solid torus axis gradient"),
        ) for i = 2:nv if !iszero(gx[i]) || !iszero(gz[i])
    ]
    return (;
        points,
        triangles,
        records,
        boxes,
        order = Int32.(search.order),
        offsets,
        adjacency,
        axis,
        inverse,
        low,
        high,
    )
end
