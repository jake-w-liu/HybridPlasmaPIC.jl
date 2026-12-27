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
        return new(
            map(_exact_rational, start),
            map(_exact_rational, finish),
            _exact_rational(charge),
        )
    end
end

struct _AycTetrahedron
    points::NTuple{4,_AdaptiveYeePoint}
    volume::_CompositeQ
    gradients::NTuple{3,_AdaptiveYeePoint}
    # Barycentric coordinate i has the sign of planes[i] . (x, y, z, 1).
    planes::NTuple{4,NTuple{4,BigInt}}
    nodal::NTuple{4,_AycRow}
    edges::NTuple{6,_AycRow}
    magnetic::NTuple{4,_AycRow}

    function _AycTetrahedron(
        points::NTuple{4,_AdaptiveYeePoint},
        volume::_CompositeQ,
        gradients::NTuple{3,_AdaptiveYeePoint},
        nodal::NTuple{4,_AycRow},
        edges::NTuple{6,_AycRow},
        magnetic::NTuple{4,_AycRow},
    )
        rows = map(row -> (row..., -_ayc_dot(row, points[1])), gradients)
        first_row = ntuple(d -> (d == 4) - sum(row -> row[d], rows), Val(4))
        planes = map(row -> first(_common_integers(row)), (first_row, rows...))
        return new(points, volume, gradients, planes, nodal, edges, magnetic)
    end
end

# The numbers of a tetrahedron that a gather uses, with bounds of their errors.
struct _AycCertified
    points::NTuple{4,NTuple{3,_BoundedDouble}}
    volume::_BoundedDouble
    gradients::NTuple{3,NTuple{3,_BoundedDouble}}
    edges::NTuple{6,Vector{Pair{Int,_BoundedDouble}}}
    magnetic::NTuple{4,Vector{Pair{Int,_BoundedDouble}}}

    function _AycCertified(tet::_AycTetrahedron)
        vectors(rows) = map(row -> map(_bounded, row), rows)
        sparse(rows) = map(row -> [id => _bounded(weight) for (id, weight) in row], rows)
        return new(
            vectors(tet.points),
            _bounded(tet.volume),
            vectors(tet.gradients),
            sparse(tet.edges),
            sparse(tet.magnetic),
        )
    end
end

# A point as integers over one positive denominator, which is the fourth entry.
function _ayc_homogeneous(point::_AdaptiveYeePoint)
    integers, unit = _common_integers(point)
    return (integers..., unit)
end

# Set `value` to the product of a plane with a point from `_ayc_homogeneous`.
function _ayc_plane_value!(value, product, plane, point)
    mpz = Base.GMP.MPZ
    mpz.mul!(value, plane[1], point[1])
    for d = 2:4
        mpz.mul!(product, plane[d], point[d])
        mpz.add!(value, product)
    end
    return value
end

"""
    AdaptiveYeeCoupling(mesh::CartesianAMRHierarchy{3}; legacy_numbering=false)

Build shared face fans and leaf tetrahedra for compatible nodal charge and
path-current deposition. Use `coupling.topology` for the matching field model.
Treat the owned geometry and interpolation data as read-only.
For a checkpoint made with global vertex and face numbering, use
`legacy_numbering=true` on the coupling and its field model's topology.
"""
struct AdaptiveYeeCoupling{T<:Union{Float32,Float64}}
    mesh::CartesianAMRHierarchy{3,T}
    topology::AdaptiveYeeTopology{T}
    tetrahedra::Vector{Vector{_AycTetrahedron}}
    certified::Vector{Vector{_AycCertified}}

    function AdaptiveYeeCoupling(
        mesh::CartesianAMRHierarchy{3,T};
        legacy_numbering::Bool = false,
    ) where {T}
        _camr_validate(mesh)
        owned = deepcopy(mesh)
        topology = AdaptiveYeeTopology(owned; legacy_numbering)
        tetrahedra = _ayc_tetrahedra(owned, topology)
        certified = [map(_AycCertified, fan) for fan in tetrahedra]
        return new{T}(owned, topology, tetrahedra, certified)
    end
end

function _ayc_add!(output, row, factor)
    for (id, weight) in row
        output[id] = get(output, id, zero(_CompositeQ)) + factor * weight
    end
    return output
end

_ayc_row(weights) =
    sort!(Pair{Int,_CompositeQ}[i => q for (i, q) in weights if !iszero(q)]; by = first)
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

function _ayc_face_fan(topology, face, lengths)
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
    point(id) =
        _ayt_chart(topology.vertices[id], face.lower, face.upper, lengths, topology.periodic_axes)
    _ayc_match_rotation!(root, topology, point, point(anchor), center, (face,))

    radials = Dict{Int,_AycRow}()
    current = copy(root)
    for (id, sign) in face.edges
        start, _ = _ayc_edge_vertices(topology, id, sign)
        radials[start] = _ayc_row(current)
        fraction = _ayc_triangle_fraction(face, topology.edges[id])
        # Stokes on this fan triangle assigns its fraction of the tile area.
        _ayc_add!(current, _ayc_identity(id, -sign), one(_CompositeQ))
        _ayc_add!(current, circle, fraction)
    end
    _ayc_row(current) == _ayc_row(root) ||
        throw(ArgumentError("adaptive Yee face-fan edge extension does not close"))
    return (; anchor, center, center_weights, radials)
end

function _ayc_cell_radials(topology, faces, corner_ids, point, center, reference_faces)
    entities = sort!(unique!([e for (f, _) in faces for (e, _) in topology.faces[f].edges]))
    vertices = sort!(unique!([v for e in entities for v in topology.edges[e].vertices]))
    indices = Dict(v => i for (i, v) in enumerate(vertices))
    parents, parent_edges, order = _ayh_edge_tree(topology, entities, vertices, indices, point)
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
        _ayc_match_rotation!(weights, topology, point, point(v), center, reference_faces)
        radials[v] = _ayc_row(weights)
    end
    return radials
end

_ayc_dot(a, b) = a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
_ayc_cross(a, b) = (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])

# The first tile of each axis fixes a rotation moment. The same local
# order also fixes ties on a fan and both magnetic trees. The sign selects
# the side even when a periodic face lies at the far end of the box.
function _ayc_local_faces(topology, boundary)
    topology.legacy_numbering && return boundary
    function key(side)
        face = topology.faces[side.first]
        return (face.axis, side.second, face.lower)
    end
    return sort(boundary; by = key)
end

function _ayc_tetrahedra(
    mesh::CartesianAMRHierarchy{3,T},
    topology::AdaptiveYeeTopology{T},
) where {T}
    lengths = map(_exact_rational, mesh.L)
    vertex_index = Dict(x => i for (i, x) in enumerate(topology.vertices))
    fans = [_ayc_face_fan(topology, face, lengths) for face in topology.faces]
    tetrahedra = [Vector{_AycTetrahedron}() for _ in topology.addresses]
    for (cell, boundary) in enumerate(topology.cell_faces)
        faces = _ayc_local_faces(topology, boundary)
        lower, upper = mesh.lower[cell], mesh.upper[cell]
        center = map((l, u) -> (l + u) / 2, lower, upper)
        chart(x) = _ayt_chart(x, lower, upper, lengths, mesh.periodic_axes)
        point_cache = Dict{Int,_AdaptiveYeePoint}()
        point(id) = get!(() -> chart(topology.vertices[id]), point_cache, id)
        raw_corners = mesh.corners[cell]
        corners = [
            vertex_index[_ayt_vertex(mesh.vertices[v], lengths, mesh.periodic_axes)] for
            v in raw_corners
        ]
        center_weights = _ayc_average(corners)
        face_cycles = _ayc_leaf_faces(topology, faces)
        radials =
            _ayc_cell_radials(topology, faces, corners, point, center, face_cycles.reference_faces)
        triangle_keys = NTuple{3,NTuple{3,Int}}[]
        volume = zero(_CompositeQ)
        for (id, face_sign) in faces
            fan, face = fans[id], topology.faces[id]
            face_center = chart(fan.center)
            center_chains = Dict{Int,_CompositeQ}(radials[fan.anchor])
            _ayc_add!(center_chains, fan.radials[fan.anchor], -one(_CompositeQ))
            _ayc_match_rotation!(
                center_chains,
                topology,
                point,
                face_center,
                center,
                face_cycles.reference_faces,
            )
            center_edge = _ayc_row(center_chains)
            for (edge, sign) in face.edges
                a, b = _ayc_edge_vertices(topology, edge, sign)
                x, y = point(a), point(b)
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
                tet_volume = abs(determinant) / 6
                points = (x, y, face_center, center)
                magnetic = _ayc_magnetic_rows(
                    topology,
                    face_cycles,
                    lifts,
                    determinant,
                    id,
                    edge,
                    face_sign,
                )
                push!(
                    tetrahedra[cell],
                    _AycTetrahedron(points, tet_volume, gradients, nodal, lifts, magnetic),
                )
                push!(triangle_keys, ((1, id, b), (1, id, a), (2, edge, 0)))
                volume += tet_volume
            end
        end
        volume == mesh.volumes[cell] ||
            throw(ArgumentError("adaptive Yee fan does not cover its leaf volume"))
        _ayc_finish_magnetic!(topology, face_cycles, tetrahedra[cell], triangle_keys, volume)
    end
    return tetrahedra
end

function _ayc_barycentric(tet, point)
    offset = map(-, point, tet.points[1])
    b, c, d = map(gradient -> _ayc_dot(gradient, offset), tet.gradients)
    return (one(eltype(offset)) - b - c - d, b, c, d)
end

function _ayc_locate(coupling, point, wall_trace)
    mesh = coupling.mesh
    if wall_trace
        all(d -> !mesh.periodic_axes[d] || 0 <= point[d] < _exact_rational(mesh.L[d]), 1:3) ||
            throw(ArgumentError("adaptive Yee wall trace requires canonical periodic coordinates"))
    end
    return _camr_locate(mesh, point; trace = wall_trace)
end

# The leaf of a point and the place of its tetrahedron in the fan of that leaf.
function _ayc_point_place(coupling, point, wall_trace)
    leaf = _ayc_locate(coupling, point, wall_trace)
    integers = _ayc_homogeneous(point)
    value, product = BigInt(0), BigInt(0)
    for (place, tet) in enumerate(coupling.tetrahedra[leaf])
        all(plane -> _ayc_plane_value!(value, product, plane, integers) >= 0, tet.planes) &&
            return leaf, place
    end
    throw(ArgumentError("adaptive Yee endpoint has no containing fan tetrahedron"))
end

function _ayc_point_tetrahedron(coupling, point; wall_trace = false)
    leaf, place = _ayc_point_place(coupling, point, wall_trace)
    tet = coupling.tetrahedra[leaf][place]
    return tet, _ayc_barycentric(tet, point)
end

# Both fields at a point of a tetrahedron, all in exact or all in certified numbers.
_ayc_point_fields(tet, point, electric, magnetic) = (
    _ayc_electric(tet, _ayc_barycentric(tet, point), electric),
    _ayc_magnetic(tet, point, magnetic),
)

function _ayc_nodal_charge!(out, coupling, point, charge; wall_trace = false)
    tet, barycentric = _ayc_point_tetrahedron(coupling, point; wall_trace)
    for (row, coefficient) in zip(tet.nodal, barycentric), (id, weight) in row
        _ayc_add_term!(out, id, charge * coefficient * weight)
    end
    return nothing
end

"""
    adaptive_yee_gather_electric(coupling, edge_integrals, point)
    adaptive_yee_gather_electric(coupling, edge_integrals, path::AdaptiveYeeTrajectory)

Evaluate the Whitney electric field at a point or return its exact average
along a straight trajectory. Points and trajectory starts use canonical
coordinates, and grounded coordinates must stay strictly interior.
Trajectories use their unwrapped periodic displacement. A stationary
trajectory returns the point field. For a moving trajectory the
deposition traversal fixes the trace on shared tetrahedron faces. A
segment lying on a leaf face follows the positive-side leaf, including
at a periodic seam, under the default geometry policy.
"""
function adaptive_yee_gather_electric(
    coupling::AdaptiveYeeCoupling,
    edge_integrals::AbstractVector,
    point::NTuple{3,_AycScalar},
)
    all(isfinite, point) || throw(ArgumentError("adaptive Yee gather coordinates must be finite"))
    values = _ayt_values(edge_integrals, length(coupling.topology.edges))
    tet, weights = _ayc_point_tetrahedron(coupling, map(_exact_rational, point))
    return _ayc_electric(tet, weights, values)
end

function adaptive_yee_gather_electric(
    coupling::AdaptiveYeeCoupling,
    edge_integrals::AbstractVector,
    path::AdaptiveYeeTrajectory,
)
    values = _ayt_values(edge_integrals, length(coupling.topology.edges))
    return _ayc_orbit_fields(coupling, values, nothing, path).electric
end

_ayc_path_fraction(seam, piece) = (last(seam) - first(seam)) * (last(piece) - first(piece))

# A field can add a uniform force on a unit of charge in each cell.
_ayc_leaf_force(electric, cell) = nothing
_ayc_add_force(field, ::Nothing) = field
_ayc_add_force(field, force) = map(+, field, force)

function _ayc_orbit_fields(
    coupling,
    electric,
    magnetic,
    path::AdaptiveYeeTrajectory,
    path_level = nothing,
)
    a, b = path.start, path.finish
    if a == b
        leaf, place = _ayc_point_place(coupling, a, false)
        tet = coupling.tetrahedra[leaf][place]
        at_rest = if electric === nothing
            nothing
        else
            edges = _ayc_electric(tet, _ayc_barycentric(tet, a), electric)
            _ayc_add_force(edges, _ayc_leaf_force(electric, leaf))
        end
        return (;
            electric = at_rest,
            magnetic = magnetic === nothing ? nothing : _ayc_magnetic(tet, a, magnetic),
            electric_integral = zero(_CompositeQ),
        )
    end

    topology = coupling.topology
    lengths, periodic = map(_exact_rational, topology.L), topology.periodic_axes
    _camr_locate(coupling.mesh, a)
    _camr_locate(coupling.mesh, _ayc_canonical_endpoint(b, lengths, periodic))
    zeros3 = ntuple(_ -> zero(_CompositeQ), Val(3))
    electric_average = Ref(zeros3)
    magnetic_average = Ref(zeros3)
    line_integral = Ref(zero(_CompositeQ))
    _ayc_each_lifted_segment(
        coupling,
        a,
        b,
        lengths,
        periodic,
    ) do tet, left, right, seam, piece, cell
        path_level === nothing ||
            (path_level[] = max(path_level[], first(coupling.mesh.addresses[cell])))
        fraction = _ayc_path_fraction(seam, piece)
        midpoint_weights = map((x, y) -> (x + y) / 2, left, right)
        if electric !== nothing
            local_edges = map(row -> _ayt_incidence_sum(row, electric), tet.edges)
            field = _ayc_electric_from_local_edges(tet, midpoint_weights, local_edges)
            force = _ayc_leaf_force(electric, cell)
            field = _ayc_add_force(field, force)
            electric_average[] = map((x, y) -> x + fraction * y, electric_average[], field)
            line_integral[] += _ayc_piece_edge_integral(left, right, local_edges)
            force === nothing || (line_integral[] += fraction * _ayc_dot(map(-, b, a), force))
        end
        if magnetic !== nothing
            midpoint = ntuple(Val(3)) do d
                sum(i -> midpoint_weights[i] * tet.points[i][d], 1:4)
            end
            field = _ayc_magnetic(tet, midpoint, magnetic)
            magnetic_average[] = map((x, y) -> x + fraction * y, magnetic_average[], field)
        end
    end
    # The independent determinant contraction gives edge work per unit
    # charge. Multiplication by the macrocharge gives eᵀ * impulse.
    electric !== nothing &&
        _ayc_dot(map(-, b, a), electric_average[]) != line_integral[] &&
        throw(ArgumentError("adaptive Yee orbit gather disagrees with deposited edge work"))
    return (;
        electric = electric === nothing ? nothing : electric_average[],
        magnetic = magnetic === nothing ? nothing : magnetic_average[],
        electric_integral = line_integral[],
    )
end

function _ayc_gradients(tet)
    first = ntuple(d -> -sum(row -> row[d], tet.gradients), 3)
    return (first, tet.gradients...)
end

function _ayc_electric(tet, weights, values)
    local_edges = map(row -> _ayt_incidence_sum(row, values), tet.edges)
    return _ayc_electric_from_local_edges(tet, weights, local_edges)
end

function _ayc_electric_from_local_edges(tet, weights, local_edges)
    gradients = _ayc_gradients(tet)
    return ntuple(Val(3)) do d
        component = zero(eltype(local_edges))
        for ((i, j), edge) in zip(_AYC_TETRA_EDGES, local_edges)
            component += edge * (weights[i] * gradients[j][d] - weights[j] * gradients[i][d])
        end
        return component
    end
end

_ayc_lerp(a, b, t) = ntuple(d -> a[d] + t * (b[d] - a[d]), 3)

# The part of the segment from x to y inside a tetrahedron, as fractions of the segment, or
# `nothing` if it has no length. Both ends share one denominator. `scratch` holds three
# integers that are overwritten.
function _ayc_clip(tet, x, y, scratch)
    left, right, product = scratch
    lo, hi = zero(_CompositeQ), one(_CompositeQ)
    for plane in tet.planes
        _ayc_plane_value!(left, product, plane, x)
        _ayc_plane_value!(right, product, plane, y)
        a, b = sign(left), sign(right)
        # A plane with the whole segment on its inner side does not cut it.
        a >= 0 && b >= 0 && continue
        a <= 0 && b <= 0 && return nothing
        cut = left // (left - right)
        a < 0 ? (lo = max(lo, cut)) : (hi = min(hi, cut))
        lo < hi || return nothing
    end
    return lo, hi
end

# The closed segment query includes both sides of a coplanar path. Match
# the point locator's half-open cells, keeping the outermost wall. This
# fixes the otherwise ambiguous normal E, tangential B and ion residence.
function _ayc_owns_trace(mesh, cell, x, y)
    for d = 1:3
        x[d] == y[d] == mesh.upper[cell][d] || continue
        x[d] == _exact_rational(mesh.L[d]) || return false
    end
    return true
end

function _ayc_each_segment(f, coupling, x, y)
    x == y && return nothing
    pieces = Tuple{_CompositeQ,_CompositeQ,_AycTetrahedron,Int}[]
    integers, unit = _common_integers((x..., y...))
    start, finish = (integers[1:3]..., unit), (integers[4:6]..., unit)
    scratch = (BigInt(0), BigInt(0), BigInt(0))
    for cell in _camr_segment(coupling.mesh, x, y)
        coupling.topology.legacy_numbering || _ayc_owns_trace(coupling.mesh, cell, x, y) || continue
        for tet in coupling.tetrahedra[cell]
            interval = _ayc_clip(tet, start, finish, scratch)
            interval === nothing || push!(pieces, (interval..., tet, cell))
        end
    end
    sort!(pieces; by = first, alg = Base.Sort.MergeSort)
    covered = zero(_CompositeQ)
    for (lo, hi, tet, cell) in pieces
        hi <= covered && continue
        lo <= covered ||
            throw(ArgumentError("adaptive Yee trajectory has an uncovered fan interval"))
        a = _ayc_barycentric(tet, _ayc_lerp(x, y, covered))
        b = _ayc_barycentric(tet, _ayc_lerp(x, y, hi))
        f(tet, a, b, (covered, hi), cell)
        covered = hi
        covered == 1 && break
    end
    covered == 1 || throw(ArgumentError("adaptive Yee trajectory leaves its fan complex"))
    return nothing
end

# Each path brings its own denominators to an exact total, so a running sum grows
# with every term and its cost grows quadratically. Adding partial sums of equal
# term counts, as carries in a binary counter, keeps most operands short. Exact
# addition makes the result independent of this order.
struct _AycTotals
    partial::Vector{Vector{_CompositeQ}}
    terms::Vector{Int}

    _AycTotals(count::Int) = new([_CompositeQ[] for _ = 1:count], zeros(Int, count))
end

_ayc_add_term!(out, i, value) = (out[i] += value; nothing)
function _ayc_add_term!(totals::_AycTotals, i::Int, value::_CompositeQ)
    iszero(value) && return nothing
    partial = totals.partial[i]
    terms = totals.terms[i] += 1
    for _ = 1:trailing_zeros(terms)
        value = pop!(partial) + value
    end
    push!(partial, value)
    return nothing
end

# The last partial sums have the fewest terms.
_ayc_total(partial::Vector{_CompositeQ}) =
    foldl(+, Iterators.reverse(partial); init = zero(_CompositeQ))
_ayc_totals(totals::_AycTotals) = map(_ayc_total, totals.partial)
function _ayc_add_totals!(out, totals::_AycTotals)
    for (i, partial) in enumerate(totals.partial)
        isempty(partial) || (out[i] += _ayc_total(partial))
    end
    return nothing
end

_ayc_whitney_path_weight(a, b, i, j) = a[i] * b[j] - a[j] * b[i]

# The charge that a path adds to a cell. `charge` is its share of the charge on the path from a to
# b. Totals of several species keep more than the residence, and they count the ions.
_ayc_add_residence!(totals::_AycTotals, cell, residence, charge, a, b) =
    _ayc_add_term!(totals, cell, residence)
_ayc_next_ion!(totals) = nothing

function _ayc_deposit_piece!(out::_AycTotals, tet, a, b, charge)
    for ((i, j), row) in zip(_AYC_TETRA_EDGES, tet.edges)
        value = charge * _ayc_whitney_path_weight(a, b, i, j)
        for (edge, weight) in row
            _ayc_add_term!(out, edge, value * weight)
        end
    end
    return nothing
end

function _ayc_piece_edge_integral(a, b, local_edges)
    total = zero(_CompositeQ)
    for ((i, j), edge) in zip(_AYC_TETRA_EDGES, local_edges)
        total += _ayc_whitney_path_weight(a, b, i, j) * edge
    end
    return total
end

function _ayc_edge_integral(coupling, values, x, y)
    total = Ref(zero(_CompositeQ))
    _ayc_each_segment(coupling, x, y) do tet, a, b, _piece, _cell
        local_edges = map(row -> _ayt_incidence_sum(row, values), tet.edges)
        total[] += _ayc_piece_edge_integral(a, b, local_edges)
    end
    return total[]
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

function _ayc_each_lifted_segment(f, coupling, a, b, lengths, periodic)
    a == b && return nothing
    cuts = _ayc_seam_breaks(a, b, lengths, periodic)
    for i = 1:length(cuts)-1
        lo, hi = cuts[i], cuts[i+1]
        center = _ayc_lerp(a, b, (lo + hi) / 2)
        shift = ntuple(3) do d
            return periodic[d] ? floor(BigInt, center[d] / lengths[d]) * lengths[d] : zero(_CompositeQ)
        end
        x = map(-, _ayc_lerp(a, b, lo), shift)
        y = map(-, _ayc_lerp(a, b, hi), shift)
        _ayc_each_segment(coupling, x, y) do tet, left, right, piece, cell
            f(tet, left, right, (lo, hi), piece, cell)
        end
    end
    return nothing
end

function _ayc_lifted_segment_current!(impulse, coupling, a, b, q, lengths, periodic)
    _ayc_each_lifted_segment(coupling, a, b, lengths, periodic) do tet, x, y, _seam, _piece, _cell
        _ayc_deposit_piece!(impulse, tet, x, y, q)
    end
    return nothing
end

function _ayc_lifted_residence_current!(
    impulse,
    leaf_charge,
    coupling,
    a,
    b,
    q,
    lengths,
    periodic,
    residence_charge = q,
)
    if a == b
        cell = _camr_locate(coupling.mesh, a)
        _ayc_add_residence!(leaf_charge, cell, residence_charge, q, a, b)
        return nothing
    end
    covered = Ref(zero(_CompositeQ))
    _ayc_each_lifted_segment(coupling, a, b, lengths, periodic) do tet, x, y, seam, piece, cell
        fraction = _ayc_path_fraction(seam, piece)
        fraction > 0 ||
            throw(ArgumentError("adaptive Yee path residence requires positive piece fractions"))
        covered[] += fraction
        if !iszero(q)
            _ayc_deposit_piece!(impulse, tet, x, y, q)
            _ayc_add_residence!(leaf_charge, cell, residence_charge * fraction, q * fraction, a, b)
        end
    end
    covered[] == 1 ||
        throw(ArgumentError("adaptive Yee path residence fractions do not sum to one"))
    return nothing
end

_ayc_canonical_endpoint(b, lengths, periodic) =
    ntuple(d -> periodic[d] ? mod(b[d], lengths[d]) : b[d], Val(3))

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
    return _ayc_deposit_current(coupling, paths, stationary_charge, nothing)
end

function _ayc_deposit_current(coupling, paths, stationary_charge, leaf_charge)
    topology = coupling.topology
    count = length(topology.vertices)
    before =
        stationary_charge === nothing ? fill(zero(_CompositeQ), count) :
        collect(_ayt_values(stationary_charge, count))
    after = copy(before)
    impulse = _AycTotals(length(topology.edges))
    lengths, periodic = map(_exact_rational, topology.L), topology.periodic_axes
    for path in paths
        _ayc_next_ion!(leaf_charge)
        a, b, q = path.start, path.finish, path.charge
        endpoint = _ayc_canonical_endpoint(b, lengths, periodic)
        if iszero(q)
            _camr_locate(coupling.mesh, a)
            _camr_locate(coupling.mesh, endpoint)
            leaf_charge === nothing && continue
        else
            _ayc_nodal_charge!(before, coupling, a, q)
            _ayc_nodal_charge!(after, coupling, endpoint, q)
        end
        if leaf_charge === nothing
            _ayc_lifted_segment_current!(impulse, coupling, a, b, q, lengths, periodic)
        else
            _ayc_lifted_residence_current!(
                impulse,
                leaf_charge,
                coupling,
                a,
                b,
                q,
                lengths,
                periodic,
            )
        end
    end
    return AdaptiveYeeCurrent(topology, before, after, _ayc_totals(impulse))
end
