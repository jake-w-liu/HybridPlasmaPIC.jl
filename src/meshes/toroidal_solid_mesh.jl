const _SolidMeridianPoint = NTuple{2,_CompositeQ}

struct _ToroidalSolidElement
    nodes::NTuple{3,Int}
    gradient::NTuple{3,_SolidMeridianPoint}
    volume::_CompositeQ
    lump::NTuple{3,_CompositeQ}
end

const _TSMBox = NTuple{4,_CompositeQ}
const _TSMSearchNode =
    @NamedTuple{bounds::_TSMBox, children::NTuple{2,Int}, elements::UnitRange{Int}}

struct _TSMImported
    input_vertex::Vector{Int}
    axis_elements::Vector{Int}
    wall_plane::Vector{Int}
    order::Vector{Int}
    tree::Vector{_TSMSearchNode}

    function _TSMImported(
        input_vertex::Vector{Int},
        axis_elements::Vector{Int},
        wall_plane::Vector{Int},
        order::Vector{Int},
        tree::Vector{_TSMSearchNode},
    )
        return new(input_vertex, axis_elements, wall_plane, order, tree)
    end
end

"""
    ToroidalSolidGrid((radial_rings, poloidal_cells); R0, a, Z0=0, T=Float64)
    ToroidalSolidGrid(vertices, triangles; R0, Z0=0, T=Float64)

Axisymmetric solid torus with a polygonal meridian wall and one independent
scalar vertex on the magnetic axis. The chart stores `(R-R0, Z-Z0)`; its
triangles fill the whole meridian, starting with a fan at the origin.
The outer ring is the equipotential boundary of the scalar Poisson problem.

Supply physical `(R,Z)` vertices and 1-based triangle triples to import a
conforming meridian with a convex wall. The supplied axis `(R0,Z0)` must be
a strict-interior vertex. See `toroidal_solid_topology` for canonical indices.
"""
struct ToroidalSolidGrid{T<:Union{Float32,Float64}}
    R0::T
    a::T
    Z0::T
    radial_rings::Int
    poloidal_cells::Int
    free::Int
    _meridian::Vector{_SolidMeridianPoint}
    _elements::Vector{_ToroidalSolidElement}
    _volume::Vector{_CompositeQ}
    _operator_scale::_CompositeQ
    _imported::Union{Nothing,_TSMImported}

    function ToroidalSolidGrid{T}(
        major::T,
        minor::T,
        height::T,
        nr::Int,
        nt::Int,
        free::Int,
        meridian::Vector{_SolidMeridianPoint},
        elements::Vector{_ToroidalSolidElement},
        volume::Vector{_CompositeQ},
        scale::_CompositeQ,
        imported::Union{Nothing,_TSMImported},
    ) where {T<:Union{Float32,Float64}}
        return new{T}(
            major,
            minor,
            height,
            nr,
            nt,
            free,
            meridian,
            elements,
            volume,
            scale,
            imported,
        )
    end
end

@inline _tsm_cross(a, b) = a[1] * b[2] - a[2] * b[1]
@inline _tsm_dot(a, b) = a[1] * b[1] + a[2] * b[2]
@inline _tsm_node(i, j, n) = 1 + (i - 1) * n + j

function _tsm_element(meridian, nodes, axis, tau)
    points = map(i -> meridian[i], nodes)
    a, b, c = points
    area2 = _tsm_cross(map(-, b, a), map(-, c, a))
    area2 > 0 || throw(ArgumentError("solid toroidal triangle has a nonpositive oriented area"))
    gradient = ntuple(Val(3)) do j
        left, right = points[mod1(j + 1, 3)], points[mod1(j + 2, 3)]
        ((left[2] - right[2]) / area2, (right[1] - left[1]) / area2)
    end
    major = map(x -> axis + x[1], points)
    sum_R = sum(major)
    area_times_turn = tau * area2 / 2
    volume = area_times_turn * sum_R / 3
    lump = map(r -> area_times_turn * (sum_R + r) / 12, major)
    return _ToroidalSolidElement(nodes, gradient, volume, lump)
end

function ToroidalSolidGrid(counts::NTuple{2,Integer}; R0, a, Z0 = 0, T::Type = Float64)
    T in (Float32, Float64) ||
        throw(ArgumentError("solid toroidal grid requires Float32 or Float64"))
    _mixed_mode(T)
    !(counts[1] isa Bool || counts[2] isa Bool) &&
        1 <= counts[1] <= typemax(Int) &&
        3 <= counts[2] <= typemax(Int) ||
        throw(ArgumentError("solid toroidal grid needs at least one radial ring and three sectors"))
    nr, nt = map(Int, counts)
    ring_nodes = Base.checked_mul(nr, nt)
    total = Base.checked_add(1, ring_nodes)
    n_elements = Base.checked_add(ring_nodes, ring_nodes - nt)
    major = _tah_initial_scalar("solid toroidal major radius", R0, T; positive = true)
    minor = _tah_initial_scalar("solid toroidal outer radius", a, T; positive = true)
    height = _tah_initial_scalar("solid toroidal axis height", Z0, T)
    major > minor ||
        throw(ArgumentError("solid toroidal wall must have positive major-radius clearance"))
    Q = _exact_rational
    axis, radius, tau = Q(major), Q(minor), Q(T(2pi))
    directions = [_exact_unit_circle(_tah_trig(T((j - 1) // nt))...) for j = 1:nt]
    meridian = Vector{_SolidMeridianPoint}(undef, total)
    z = zero(_CompositeQ)
    meridian[1] = (z, z)
    for i = 1:nr, j = 1:nt
        s, c = directions[j]
        r = radius * i / nr
        meridian[_tsm_node(i, j, nt)] = (r * c, r * s)
    end

    elements = _ToroidalSolidElement[]
    sizehint!(elements, n_elements)
    for j = 1:nt
        jp = mod1(j + 1, nt)
        nodes = (1, _tsm_node(1, j, nt), _tsm_node(1, jp, nt))
        push!(elements, _tsm_element(meridian, nodes, axis, tau))
    end
    for i = 2:nr, j = 1:nt
        jp = mod1(j + 1, nt)
        inner, inner_next = _tsm_node(i - 1, j, nt), _tsm_node(i - 1, jp, nt)
        outer, outer_next = _tsm_node(i, j, nt), _tsm_node(i, jp, nt)
        push!(elements, _tsm_element(meridian, (inner, outer, outer_next), axis, tau))
        push!(elements, _tsm_element(meridian, (inner, outer_next, inner_next), axis, tau))
    end
    return _tsm_finish_grid(major, minor, height, nr, nt, meridian, elements, nothing)
end

function _tsm_finish_grid(
    major::T,
    minor::T,
    height::T,
    nr,
    nt,
    meridian,
    elements,
    imported,
) where {T}
    total = length(meridian)
    volume, scale = zeros(_CompositeQ, total), zeros(_CompositeQ, total)
    for element in elements, i = 1:3
        node = element.nodes[i]
        volume[node] += element.lump[i]
        row_bound = sum(g -> abs(_tsm_dot(element.gradient[i], g)), element.gradient)
        scale[node] += element.volume * row_bound
    end
    for value in volume
        _tah_round(T, value, "solid toroidal vertex volume"; preserve_nonzero = true)
    end
    free = total - nt
    return ToroidalSolidGrid{T}(
        major,
        minor,
        height,
        nr,
        nt,
        free,
        meridian,
        elements,
        volume,
        maximum(view(scale, 1:free)),
        imported,
    )
end

gridsize(mesh::ToroidalSolidGrid) = (length(mesh._meridian),)

"""
    toroidal_solid_topology(mesh)

Detached chart vertices, oriented triangles, free and wall indices, and exact
represented vertex-lumped physical volumes. Vertex 1 is the magnetic axis.
For an imported mesh, `input_vertex[i]` maps canonical vertex `i` to the
supplied vertex list.
"""
function toroidal_solid_topology(mesh::ToroidalSolidGrid)
    topology = (
        meridian = mesh._meridian,
        triangles = [element.nodes for element in mesh._elements],
        free = 1:mesh.free,
        wall = (mesh.free+1):length(mesh._meridian),
        volume = mesh._volume,
    )
    imported = mesh._imported
    if imported !== nothing
        topology = merge(
            topology,
            (geometry = :imported_convex_meridian_p1_v1, input_vertex = imported.input_vertex),
        )
    end
    return deepcopy(topology)
end

function _tsm_axis_elements(mesh)
    imported = mesh._imported
    return imported === nothing ? (1:mesh.poloidal_cells) : imported.axis_elements
end

_tsm_upper(p) = p[2] > 0 || (iszero(p[2]) && p[1] >= 0)

function _tsm_sector(mesh, p)
    upper = _tsm_upper(p)
    lo, hi = 1, mesh.poloidal_cells + 1
    while hi - lo > 1
        mid = lo + ((hi - lo) >>> 1)
        direction = mesh._meridian[mesh.free+mid]
        direction_upper = _tsm_upper(direction)
        before = direction_upper == upper ? _tsm_cross(direction, p) >= 0 : direction_upper
        if before
            lo = mid
        else
            hi = mid
        end
    end
    return lo
end

function _tsm_barycentric(mesh, element, p)
    offset = map(-, p, mesh._meridian[element.nodes[1]])
    b = _tsm_dot(element.gradient[2], offset)
    c = _tsm_dot(element.gradient[3], offset)
    return (1 - b - c, b, c)
end

function _tsm_locate_index(mesh, p)
    if all(iszero, p)
        z = zero(_CompositeQ)
        return first(_tsm_axis_elements(mesh)), (one(_CompositeQ), z, z)
    end
    imported = mesh._imported
    imported === nothing || return _tsm_locate_imported(mesh, imported, p)
    nt = mesh.poloidal_cells
    j = _tsm_sector(mesh, p)
    a = mesh._meridian[mesh.free+j]
    b = mesh._meridian[mesh.free+mod1(j + 1, nt)]
    denominator = _tsm_cross(a, b)
    left, right = _tsm_cross(p, b) / denominator, _tsm_cross(a, p) / denominator
    radius = left + right
    left >= 0 && right >= 0 && 0 < radius <= 1 ||
        throw(ArgumentError("particle is outside the solid toroidal polygon"))
    ring = ceil(Int, radius * mesh.radial_rings)
    index = ring == 1 ? j : nt + 2 * ((ring - 2) * nt + j - 1) + 1
    barycentric = _tsm_barycentric(mesh, mesh._elements[index], p)
    if ring > 1 && any(<(0), barycentric)
        index += 1
        barycentric = _tsm_barycentric(mesh, mesh._elements[index], p)
    end
    all(>=(0), barycentric) ||
        throw(ArgumentError("solid toroidal point does not belong to its meridian element"))
    return index, barycentric
end

function _tsm_locate(mesh, p)
    index, shape = _tsm_locate_index(mesh, p)
    return mesh._elements[index], shape
end
