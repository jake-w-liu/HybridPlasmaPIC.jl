const _AdaptiveYeePoint = NTuple{3,_CompositeQ}
const _AdaptiveYeeLine = Tuple{Int,_AdaptiveYeePoint}
const _AdaptiveYeeSegment = Tuple{_AdaptiveYeeLine,_CompositeQ,_CompositeQ}

struct _AdaptiveYeeEdge
    axis::Int
    lower::_AdaptiveYeePoint
    upper::_AdaptiveYeePoint
    vertices::NTuple{2,Int}

    function _AdaptiveYeeEdge(
        axis::Int,
        lower::_AdaptiveYeePoint,
        upper::_AdaptiveYeePoint,
        vertices::NTuple{2,Int},
    )
        return new(axis, lower, upper, vertices)
    end
end

struct _AdaptiveYeeFace
    axis::Int
    lower::_AdaptiveYeePoint
    upper::_AdaptiveYeePoint
    cells::NTuple{2,Int}
    edges::Vector{Pair{Int,Int}}

    function _AdaptiveYeeFace(
        axis::Int,
        lower::_AdaptiveYeePoint,
        upper::_AdaptiveYeePoint,
        cells::NTuple{2,Int},
        edges::Vector{Pair{Int,Int}},
    )
        return new(axis, lower, upper, cells, edges)
    end
end

"""
    AdaptiveYeeTopology(mesh::CartesianAMRHierarchy{3})

Build the oriented vertex, edge, face and leaf complex of a 3D Cartesian AMR
hierarchy. Interface faces are actual coarse/fine tiles and shared edges are
split at all incident tile endpoints. Periodic copies share vertices and edges.
The topology owns its arrays. Treat its derived geometry and incidence as
read-only. Values on this complex are integrals on oriented entities.
"""
struct AdaptiveYeeTopology{T<:Union{Float32,Float64}}
    nbase::NTuple{3,Int}
    L::NTuple{3,T}
    periodic_axes::NTuple{3,Bool}
    addresses::Vector{Tuple{Int,NTuple{3,Int}}}
    cell_volumes::Vector{_CompositeQ}
    vertices::Vector{_AdaptiveYeePoint}
    edges::Vector{_AdaptiveYeeEdge}
    faces::Vector{_AdaptiveYeeFace}
    cell_faces::Vector{Vector{Pair{Int,Int}}}

    function AdaptiveYeeTopology(mesh::CartesianAMRHierarchy{D,T}) where {D,T}
        D == 3 || throw(ArgumentError("adaptive Yee topology requires a 3D hierarchy"))
        any(mesh.neumann_axes) &&
            throw(ArgumentError("adaptive Yee topology requires periodic or PEC field faces"))
        _camr_validate(mesh)
        vertices, edges, faces, cell_faces = _ayt_layout(mesh)
        return new{T}(
            mesh.nbase,
            mesh.L,
            mesh.periodic_axes,
            copy(mesh.addresses),
            copy(mesh.volumes),
            vertices,
            edges,
            faces,
            cell_faces,
        )
    end
end

_ayt_vertex(x, lengths, periodic) =
    ntuple(d -> periodic[d] && x[d] == lengths[d] ? zero(_CompositeQ) : x[d], 3)

function _ayt_face_sides(face, lengths, periodic)
    a, b = mod1(face.axis + 1, 3), mod1(face.axis + 2, 3)
    l, u = face.lower, face.upper
    function side(axis, corner, sign)
        fixed = _ayt_vertex(Base.setindex(corner, zero(_CompositeQ), axis), lengths, periodic)
        return ((axis, fixed), l[axis], u[axis], sign)
    end
    return (
        side(a, l, 1),
        side(b, Base.setindex(l, u[a], a), 1),
        side(a, Base.setindex(l, u[b], b), -1),
        side(b, l, -1),
    )
end

function _ayt_layout(mesh::CartesianAMRHierarchy{3})
    lengths = map(_exact_rational, mesh.L)
    periodic = mesh.periodic_axes
    coordinates =
        [face for face in mesh.faces if !periodic[face.axis] || (face.left != 0 && face.right != 0)]
    for seam in mesh.seams
        push!(
            coordinates,
            _CartesianAMRFace(seam.axis, seam.left, seam.right, seam.lower, seam.upper, seam.area),
        )
    end

    # The full union of cuts on each line also splits neighboring larger face
    # edges. A split discovered on one face is therefore shared by every owner.
    sides = [_ayt_face_sides(face, lengths, periodic) for face in coordinates]
    cuts = Dict{_AdaptiveYeeLine,Vector{_CompositeQ}}()
    for face_sides in sides, (line, first, last, _) in face_sides
        push!(get!(() -> _CompositeQ[], cuts, line), first, last)
    end
    foreach(c -> sort!(unique!(c)), values(cuts))

    vertices = _AdaptiveYeePoint[]
    vertex_index = Dict{_AdaptiveYeePoint,Int}()
    edges = _AdaptiveYeeEdge[]
    edge_index = Dict{_AdaptiveYeeSegment,Int}()
    faces = _AdaptiveYeeFace[]
    cell_faces = [Pair{Int,Int}[] for _ in mesh.addresses]
    side_areas = fill(zero(_CompositeQ), 6, length(cell_faces))
    function vertex(x)
        canonical = _ayt_vertex(x, lengths, periodic)
        return get!(vertex_index, canonical) do
            push!(vertices, canonical)
            length(vertices)
        end
    end
    function edge(line, first, last)
        return get!(edge_index, (line, first, last)) do
            axis, fixed = line
            l, u = Base.setindex(fixed, first, axis), Base.setindex(fixed, last, axis)
            push!(edges, _AdaptiveYeeEdge(axis, l, u, (vertex(l), vertex(u))))
            length(edges)
        end
    end
    function add_cell(cell, face, axis, sign, area)
        iszero(cell) && return nothing
        push!(cell_faces[cell], face => sign)
        side_areas[2axis-Int(sign < 0), cell] += area
        return nothing
    end

    for (face, face_sides) in zip(coordinates, sides)
        boundary = Pair{Int,Int}[]
        for (line, first, last, sign) in face_sides
            points = cuts[line]
            lo, hi = searchsortedfirst(points, first), searchsortedfirst(points, last)
            segments = sign > 0 ? (lo:(hi-1)) : ((hi-1):-1:lo)
            for i in segments
                push!(boundary, edge(line, points[i], points[i+1]) => sign)
            end
        end
        push!(
            faces,
            _AdaptiveYeeFace(face.axis, face.lower, face.upper, (face.left, face.right), boundary),
        )
        add_cell(face.left, length(faces), face.axis, 1, face.area)
        add_cell(face.right, length(faces), face.axis, -1, face.area)
    end
    _ayt_check_incidence(mesh, edges, faces, cell_faces, side_areas)
    return vertices, edges, faces, cell_faces
end

function _ayt_check_incidence(mesh, edges, faces, cell_faces, side_areas)
    for face in faces
        vertices = Dict{Int,Int}()
        for (edge, sign) in face.edges
            tail, head = edges[edge].vertices
            vertices[tail] = get(vertices, tail, 0) - sign
            vertices[head] = get(vertices, head, 0) + sign
        end
        all(iszero, values(vertices)) ||
            throw(ArgumentError("adaptive Yee face has an open oriented edge boundary"))
    end
    for (cell, boundary) in enumerate(cell_faces)
        for axis = 1:3
            area = prod(
                d -> d == axis ? one(_CompositeQ) : mesh.upper[cell][d] - mesh.lower[cell][d],
                1:3,
            )
            side_areas[2axis-1, cell] == side_areas[2axis, cell] == area ||
                throw(ArgumentError("adaptive Yee face tiles do not cover a leaf side"))
        end
        edge_counts = Dict{Int,Int}()
        for (face, face_sign) in boundary, (edge, edge_sign) in faces[face].edges
            edge_counts[edge] = get(edge_counts, edge, 0) + face_sign * edge_sign
        end
        all(iszero, values(edge_counts)) ||
            throw(ArgumentError("adaptive Yee leaf has an open oriented face boundary"))
    end
    return nothing
end

function _ayt_topology_mesh(topology)
    refined = Set{Tuple{Int,NTuple{3,Int}}}()
    # A leaf denominator must fit in Int before reconstructing its ancestors.
    max_level = minimum(leading_zeros, topology.nbase) - 1
    for leaf in topology.addresses
        level, index = leaf
        0 <= level <= max_level && all(d -> 1 <= index[d] <= (topology.nbase[d] << level), 1:3) ||
            throw(ArgumentError("adaptive Maxwell leaf address is outside its dyadic level"))
        ancestor = leaf
        while ancestor[1] > 0
            ancestor = _camr_parent(ancestor)
            ancestor in refined && break
            push!(refined, ancestor)
        end
    end
    mesh = CartesianAMRHierarchy(
        topology.nbase,
        topology.L,
        sort!(collect(refined));
        periodic = topology.periodic_axes,
    )
    isequal(mesh.addresses, topology.addresses) ||
        throw(ArgumentError("adaptive Maxwell leaves are not a canonical dyadic hierarchy"))
    return mesh
end
