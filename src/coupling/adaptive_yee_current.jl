const _AycRow = Vector{Pair{Int,_CompositeQ}}
const _AycScalar = Union{Integer,Rational,Float32,Float64}
const _AYC_TETRA_EDGES = ((1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4))

"""
    AdaptiveYeeTrajectory(start, finish, charge)

One prescribed, straight three-dimensional path with constant macrocharge.
The starting point is canonical. A periodic finishing coordinate is lifted to
the real line, so its winding is explicit. Grounded coordinates stay interior.
"""
struct AdaptiveYeeTrajectory
    start::_AdaptiveYeePoint
    finish::_AdaptiveYeePoint
    charge::_CompositeQ

    function AdaptiveYeeTrajectory(
        start::NTuple{3,_AycScalar},
        finish::NTuple{3,_AycScalar},
        charge::_AycScalar,
    )
        all(isfinite, start) && all(isfinite, finish) && isfinite(charge) ||
            throw(ArgumentError("adaptive Yee trajectory coordinates and charge must be finite"))
        return new(map(_exact_rational, start), map(_exact_rational, finish), _exact_rational(charge))
    end
end

struct _AycTetrahedron
    origin::_AdaptiveYeePoint
    gradients::NTuple{3,_AdaptiveYeePoint}
    nodal::NTuple{4,_AycRow}
    edges::NTuple{6,_AycRow}
end

"""
    AdaptiveYeeCoupling(mesh::CartesianAMRHierarchy{3})

Build shared face fans and leaf tetrahedra for compatible nodal charge and
path-current deposition. Use `coupling.topology` for the matching field model.
Treat the owned geometry and interpolation data as read-only.
"""
struct AdaptiveYeeCoupling{T<:Union{Float32,Float64},R<:Tuple}
    mesh::CartesianAMRHierarchy{3,T,R}
    topology::AdaptiveYeeTopology{T}
    tetrahedra::Vector{Vector{_AycTetrahedron}}

    function AdaptiveYeeCoupling(mesh::CartesianAMRHierarchy{3,T,R}) where {T,R}
        _camr_validate(mesh)
        owned = CartesianAMRHierarchy(mesh.nbase, mesh.L, mesh.refinements; periodic = mesh.periodic_axes)
        topology = AdaptiveYeeTopology(owned)
        return new{T,R}(owned, topology, _ayc_tetrahedra(owned, topology))
    end
end

function _ayc_add!(output, row, factor)
    for (id, weight) in row
        output[id] = get(output, id, zero(_CompositeQ)) + factor * weight
    end
    return output
end

_ayc_row(weights) = sort!(Pair{Int,_CompositeQ}[i => q for (i, q) in weights if !iszero(q)]; by = first)
function _ayc_average(ids)
    weight = inv(_CompositeQ(length(ids)))
    return Pair{Int,_CompositeQ}[i => weight for i in ids]
end
_ayc_identity(id, sign = 1) = _AycRow([id => _CompositeQ(sign)])

function _ayc_edge_vertices(topology, id, sign)
    tail, head = topology.edges[id].vertices
    return sign > 0 ? (tail, head) : (head, tail)
end

function _ayc_check_lift(topology, chain, tail_shape, head_shape)
    balance = Dict{Int,_CompositeQ}()
    z = zero(_CompositeQ)
    for (id, weight) in chain
        tail, head = topology.edges[id].vertices
        balance[tail] = get(balance, tail, z) - weight
        balance[head] = get(balance, head, z) + weight
    end
    _ayc_add!(balance, tail_shape, one(_CompositeQ))
    _ayc_add!(balance, head_shape, -one(_CompositeQ))
    all(iszero, values(balance)) ||
        throw(ArgumentError("adaptive Yee virtual edge boundary differs from its endpoint shapes"))
    return nothing
end

function _ayc_face_fan(topology, face)
    corners = _ayh_face_corners(topology, face)
    anchor, _ = _ayc_edge_vertices(topology, first(face.edges)...)
    center = map((l, u) -> (l + u) / 2, face.lower, face.upper)
    center_weights = _ayc_average(corners)
    circle = _AycRow([id => _CompositeQ(sign) for (id, sign) in face.edges])
    root = Dict{Int,_CompositeQ}()
    prefix = _AycRow()
    for (id, sign) in face.edges
        start, _ = _ayc_edge_vertices(topology, id, sign)
        start in corners && _ayc_add!(root, prefix, inv(_CompositeQ(4)))
        push!(prefix, id => _CompositeQ(sign))
    end

    radials = Dict{Int,_AycRow}()
    current = copy(root)
    for (id, sign) in face.edges
        start, _ = _ayc_edge_vertices(topology, id, sign)
        radials[start] = _ayc_row(current)
        edge = topology.edges[id]
        d = edge.axis
        fraction = (edge.upper[d] - edge.lower[d]) / (4 * (face.upper[d] - face.lower[d]))
        # Stokes on this fan triangle assigns its fraction of the tile area.
        _ayc_add!(current, _ayc_identity(id, -sign), one(_CompositeQ))
        _ayc_add!(current, circle, fraction)
    end
    _ayc_row(current) == _ayc_row(root) ||
        throw(ArgumentError("adaptive Yee face-fan edge extension does not close"))
    return (; anchor, center, center_weights, radials)
end

function _ayc_cell_radials(topology, faces, corner_ids)
    entities = sort!(unique!([e for (f, _) in faces for (e, _) in topology.faces[f].edges]))
    vertices = sort!(unique!([v for e in entities for v in topology.edges[e].vertices]))
    indices = Dict(v => i for (i, v) in enumerate(vertices))
    parents, parent_edges, order = _ayh_edge_tree(topology, entities, vertices, indices)
    paths = [_AycRow() for _ in vertices]
    for j in order[2:end]
        id = entities[parent_edges[j]]
        sign = topology.edges[id].vertices[2] == vertices[j] ? 1 : -1
        paths[j] = copy(paths[parents[j]])
        push!(paths[j], id => _CompositeQ(sign))
    end
    root = Dict{Int,_CompositeQ}()
    for (v, w) in _ayc_average(corner_ids)
        _ayc_add!(root, paths[indices[v]], w)
    end
    radials = Dict{Int,_AycRow}()
    for (j, v) in enumerate(vertices)
        weights = copy(root)
        _ayc_add!(weights, paths[j], -one(_CompositeQ))
        radials[v] = _ayc_row(weights)
    end
    return radials
end

_ayc_dot(a, b) = a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
_ayc_cross(a, b) =
    (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])

function _ayc_local_point(mesh, cell, point, lengths)
    wrapped = _ayt_vertex(point, lengths, mesh.periodic_axes)
    local_point = ntuple(3) do d
        x = wrapped[d]
        return mesh.periodic_axes[d] && x < mesh.lower[cell][d] ? x + lengths[d] : x
    end
    all(d -> mesh.lower[cell][d] <= local_point[d] <= mesh.upper[cell][d], 1:3) ||
        throw(ArgumentError("adaptive Yee fan vertex is outside its owning leaf"))
    return local_point
end

function _ayc_tetrahedra(mesh, topology)
    lengths = map(_exact_rational, mesh.L)
    vertex_index = Dict(x => i for (i, x) in enumerate(topology.vertices))
    fans = [_ayc_face_fan(topology, face) for face in topology.faces]
    tetrahedra = [Vector{_AycTetrahedron}() for _ in topology.addresses]
    for (cell, faces) in enumerate(topology.cell_faces)
        center = map((l, u) -> (l + u) / 2, mesh.lower[cell], mesh.upper[cell])
        raw_corners = mesh.corners[cell]
        corners = [
            vertex_index[_ayt_vertex(mesh.vertices[v], lengths, mesh.periodic_axes)]
            for v in raw_corners
        ]
        center_weights = _ayc_average(corners)
        radials = _ayc_cell_radials(topology, faces, corners)
        volume = zero(_CompositeQ)
        for (id, _) in faces
            fan, face = fans[id], topology.faces[id]
            face_center = _ayc_local_point(mesh, cell, fan.center, lengths)
            center_chains = Dict{Int,_CompositeQ}(radials[fan.anchor])
            _ayc_add!(center_chains, fan.radials[fan.anchor], -one(_CompositeQ))
            center_edge = _ayc_row(center_chains)
            for (edge, sign) in face.edges
                a, b = _ayc_edge_vertices(topology, edge, sign)
                x = _ayc_local_point(mesh, cell, topology.vertices[a], lengths)
                y = _ayc_local_point(mesh, cell, topology.vertices[b], lengths)
                u, v, w = map(-, y, x), map(-, face_center, x), map(-, center, x)
                determinant = _ayc_dot(u, _ayc_cross(v, w))
                iszero(determinant) &&
                    throw(ArgumentError("adaptive Yee fan contains a degenerate tetrahedron"))
                gradients = map(
                    row -> map(x -> x / determinant, row),
                    (_ayc_cross(v, w), _ayc_cross(w, u), _ayc_cross(u, v)),
                )
                nodal = (_ayc_identity(a), _ayc_identity(b), fan.center_weights, center_weights)
                lifts = (
                    _ayc_identity(edge, sign),
                    fan.radials[a],
                    radials[a],
                    fan.radials[b],
                    radials[b],
                    center_edge,
                )
                for ((i, j), lift) in zip(_AYC_TETRA_EDGES, lifts)
                    _ayc_check_lift(topology, lift, nodal[i], nodal[j])
                end
                push!(tetrahedra[cell], _AycTetrahedron(x, gradients, nodal, lifts))
                volume += abs(determinant) / 6
            end
        end
        volume == mesh.volumes[cell] ||
            throw(ArgumentError("adaptive Yee fan does not cover its leaf volume"))
    end
    return tetrahedra
end

function _ayc_barycentric(tet, point)
    offset = map(-, point, tet.origin)
    b, c, d = map(gradient -> _ayc_dot(gradient, offset), tet.gradients)
    return (1 - b - c - d, b, c, d)
end

function _ayc_point_tetrahedron(coupling, point)
    leaf = _camr_locate(coupling.mesh, point)
    for tet in coupling.tetrahedra[leaf]
        barycentric = _ayc_barycentric(tet, point)
        all(>=(zero(_CompositeQ)), barycentric) && return tet, barycentric
    end
    throw(ArgumentError("adaptive Yee endpoint has no containing fan tetrahedron"))
end

function _ayc_nodal_charge!(out, coupling, point, charge)
    tet, barycentric = _ayc_point_tetrahedron(coupling, point)
    for (row, coefficient) in zip(tet.nodal, barycentric), (id, weight) in row
        out[id] += charge * coefficient * weight
    end
    return nothing
end

"""
    adaptive_yee_gather_electric(coupling, edge_integrals, point)

Evaluate the Whitney electric field used by the path current. Points use
canonical coordinates and strict interior positions on grounded axes.
"""
function adaptive_yee_gather_electric(
    coupling::AdaptiveYeeCoupling,
    edge_integrals::AbstractVector,
    point::NTuple{3,_AycScalar},
)
    all(isfinite, point) ||
        throw(ArgumentError("adaptive Yee gather coordinates must be finite"))
    values = _ayt_values(edge_integrals, length(coupling.topology.edges))
    tet, weights = _ayc_point_tetrahedron(coupling, map(_exact_rational, point))
    first_gradient = ntuple(d -> -sum(row -> row[d], tet.gradients), 3)
    gradients = (first_gradient, tet.gradients...)
    field = [zero(_CompositeQ) for _ = 1:3]
    for ((i, j), row) in zip(_AYC_TETRA_EDGES, tet.edges)
        value = _ayt_incidence_sum(row, values)
        for d = 1:3
            field[d] += value * (weights[i] * gradients[j][d] - weights[j] * gradients[i][d])
        end
    end
    return Tuple(field)
end

_ayc_lerp(a, b, t) = ntuple(d -> a[d] + t * (b[d] - a[d]), 3)

function _ayc_clip(tet, x, y)
    a, b = _ayc_barycentric(tet, x), _ayc_barycentric(tet, y)
    lo, hi = zero(_CompositeQ), one(_CompositeQ)
    for (left, right) in zip(a, b)
        delta = right - left
        if iszero(delta)
            left >= 0 || return nothing
        elseif delta > 0
            lo = max(lo, -left / delta)
        else
            hi = min(hi, -left / delta)
        end
        lo < hi || return nothing
    end
    return lo, hi
end

function _ayc_segment_current!(out, coupling, x, y, charge)
    x == y && return nothing
    pieces = Tuple{_CompositeQ,_CompositeQ,_AycTetrahedron}[]
    for cell in _camr_segment(coupling.mesh, x, y), tet in coupling.tetrahedra[cell]
        interval = _ayc_clip(tet, x, y)
        interval === nothing || push!(pieces, (interval..., tet))
    end
    sort!(pieces; by = first, alg = Base.Sort.MergeSort)
    covered = zero(_CompositeQ)
    for (lo, hi, tet) in pieces
        hi <= covered && continue
        lo <= covered ||
            throw(ArgumentError("adaptive Yee trajectory has an uncovered fan interval"))
        a = _ayc_barycentric(tet, _ayc_lerp(x, y, covered))
        b = _ayc_barycentric(tet, _ayc_lerp(x, y, hi))
        for ((i, j), row) in zip(_AYC_TETRA_EDGES, tet.edges)
            value = charge * (a[i] * b[j] - a[j] * b[i])
            for (edge, weight) in row
                out[edge] += value * weight
            end
        end
        covered = hi
        covered == 1 && break
    end
    covered == 1 || throw(ArgumentError("adaptive Yee trajectory leaves its fan complex"))
    return nothing
end

function _ayc_seam_breaks(a, b, lengths, periodic)
    bounds = ntuple(3) do d
        if !periodic[d] || a[d] == b[d]
            return one(BigInt), zero(BigInt)
        end
        lo, hi = minmax(a[d], b[d])
        return floor(BigInt, lo / lengths[d]) + 1, ceil(BigInt, hi / lengths[d]) - 1
    end
    cuts = _CompositeQ[0, 1]
    count = sum(x -> max(zero(BigInt), x[2] - x[1] + 1), bounds)
    count <= typemax(Int) - 2 ||
        throw(ArgumentError("adaptive Yee trajectory periodic seam count does not fit Int"))
    for d = 1:3
        lo, hi = bounds[d]
        for plane = lo:hi
            push!(cuts, (plane * lengths[d] - a[d]) / (b[d] - a[d]))
        end
    end
    return sort!(unique!(cuts))
end

"""
    adaptive_yee_deposit_current(coupling, paths; stationary_charge=nothing)

Deposit exact endpoint nodal charges and time-integrated edge current from
prescribed trajectories. A stationary nodal background is included at both
endpoints. The returned `AdaptiveYeeCurrent` checks all-node continuity.
"""
function adaptive_yee_deposit_current(
    coupling::AdaptiveYeeCoupling,
    paths::AbstractVector{AdaptiveYeeTrajectory};
    stationary_charge = nothing,
)
    topology = coupling.topology
    count = length(topology.vertices)
    before = stationary_charge === nothing ? fill(zero(_CompositeQ), count) :
             collect(_ayt_values(stationary_charge, count))
    after = copy(before)
    impulse = fill(zero(_CompositeQ), length(topology.edges))
    lengths, periodic = map(_exact_rational, topology.L), topology.periodic_axes
    for path in paths
        a, b, q = path.start, path.finish, path.charge
        endpoint = ntuple(d -> periodic[d] ? mod(b[d], lengths[d]) : b[d], 3)
        if iszero(q)
            _camr_locate(coupling.mesh, a)
            _camr_locate(coupling.mesh, endpoint)
            continue
        end
        _ayc_nodal_charge!(before, coupling, a, q)
        _ayc_nodal_charge!(after, coupling, endpoint, q)
        cuts = _ayc_seam_breaks(a, b, lengths, periodic)
        for i = 1:length(cuts)-1
            lo, hi = cuts[i], cuts[i+1]
            center = _ayc_lerp(a, b, (lo + hi) / 2)
            shift = ntuple(3) do d
                return periodic[d] ? floor(BigInt, center[d] / lengths[d]) * lengths[d] :
                       zero(_CompositeQ)
            end
            x = map(-, _ayc_lerp(a, b, lo), shift)
            y = map(-, _ayc_lerp(a, b, hi), shift)
            _ayc_segment_current!(impulse, coupling, x, y, q)
        end
    end
    return AdaptiveYeeCurrent(topology, before, after, impulse)
end
