# Serial Cartesian dyadic forest. Only valid leaves are physical integration cells.
struct _CartesianAMRPatch{D}
    parent::Int
    level::Int
    cells::Vector{Tuple{Int,NTuple{D,Int}}}
    valid::Vector{Bool}
    covered::Vector{Bool}
    leaves::Vector{Int}
end
struct _CartesianAMRGhostCell{D}
    index::NTuple{D,Int}
    lower::NTuple{D,_CompositeQ}
    upper::NTuple{D,_CompositeQ}
    periodic_shift::NTuple{D,Int}
    exterior::NTuple{D,Int}
    sources::Vector{Pair{Int,_CompositeQ}}

    function _CartesianAMRGhostCell(
        index::NTuple{D,Int},
        lower::NTuple{D,_CompositeQ},
        upper::NTuple{D,_CompositeQ},
        periodic_shift::NTuple{D,Int},
        exterior::NTuple{D,Int},
        sources::Vector{Pair{Int,_CompositeQ}},
    ) where {D}
        return new{D}(index, lower, upper, periodic_shift, exterior, sources)
    end
end

struct _CartesianAMRFace{D}
    axis::Int
    left::Int
    right::Int
    lower::NTuple{D,_CompositeQ}
    upper::NTuple{D,_CompositeQ}
    area::_CompositeQ
end
struct _CartesianAMRSeam{D}
    axis::Int
    left::Int
    right::Int
    lower::NTuple{D,_CompositeQ}
    upper::NTuple{D,_CompositeQ}
    area::_CompositeQ
    shift::NTuple{D,Int}
end
struct CartesianAMRHierarchy{D,T<:Union{Float32,Float64}}
    nbase::NTuple{D,Int}
    L::NTuple{D,T}
    # The type does not name the number of refinements, because each new number would compile the
    # solvers again.
    refinements::Tuple{Vararg{Tuple{Int,NTuple{D,Int}}}}
    periodic::Bool
    periodic_axes::NTuple{D,Bool}
    neumann_axes::NTuple{D,Bool}
    patches::Vector{_CartesianAMRPatch{D}}
    addresses::Vector{Tuple{Int,NTuple{D,Int}}}
    lower::Vector{NTuple{D,_CompositeQ}}
    upper::Vector{NTuple{D,_CompositeQ}}
    volumes::Vector{_CompositeQ}
    vertices::Vector{NTuple{D,_CompositeQ}}
    corners::Vector{Vector{Int}}
    rows::Vector{Vector{Pair{Int,_CompositeQ}}}
    masters::Vector{Int}
    free::Vector{Int}
    boundary::Vector{Int}
    gauge::Int
    free_index::Vector{Int}
    faces::Vector{_CartesianAMRFace{D}}
    seams::Vector{_CartesianAMRSeam{D}}
    refined::Dict{Tuple{Int,NTuple{D,Int}},Int}
    leaf_index::Dict{Tuple{Int,NTuple{D,Int}},Int}
    # A copy that shares no array or number with this mesh and shows whether it was changed.
    original::Union{Nothing,CartesianAMRHierarchy{D,T}}

    function CartesianAMRHierarchy{D,T}(
        nbase::NTuple{D,Int},
        L::NTuple{D,T},
        refinements::Tuple{Vararg{Tuple{Int,NTuple{D,Int}}}},
        periodic_axes::NTuple{D,Bool},
        neumann_axes::NTuple{D,Bool},
        patches::Vector{_CartesianAMRPatch{D}},
        addresses::Vector{Tuple{Int,NTuple{D,Int}}},
        lower::Vector{NTuple{D,_CompositeQ}},
        upper::Vector{NTuple{D,_CompositeQ}},
        volumes::Vector{_CompositeQ},
        vertices::Vector{NTuple{D,_CompositeQ}},
        corners::Vector{Vector{Int}},
        rows::Vector{Vector{Pair{Int,_CompositeQ}}},
        masters::Vector{Int},
        free::Vector{Int},
        boundary::Vector{Int},
        gauge::Int,
        free_index::Vector{Int},
        faces::Vector{_CartesianAMRFace{D}},
        seams::Vector{_CartesianAMRSeam{D}},
        refined::Dict{Tuple{Int,NTuple{D,Int}},Int},
        leaf_index::Dict{Tuple{Int,NTuple{D,Int}},Int},
        original::Union{Nothing,CartesianAMRHierarchy{D,T}},
    ) where {D,T<:Union{Float32,Float64}}
        return new{D,T}(
            nbase,
            L,
            refinements,
            all(periodic_axes),
            periodic_axes,
            neumann_axes,
            patches,
            addresses,
            lower,
            upper,
            volumes,
            vertices,
            corners,
            rows,
            masters,
            free,
            boundary,
            gauge,
            free_index,
            faces,
            seams,
            refined,
            leaf_index,
            original,
        )
    end
end
_camr_bits(::Val{D}) where {D} = [ntuple(d -> (k >> (d - 1)) & 1, D) for k = 0:((1<<D)-1)]
function _camr_indices(n::NTuple{D,Int}) where {D}
    count = 1
    for value in n
        count = Base.checked_mul(count, value)
    end
    result = NTuple{D,Int}[]
    sizehint!(result, count)
    for I in CartesianIndices(n)
        push!(result, Tuple(I))
    end
    return result
end
function _camr_hierarchy(
    n::NTuple{D,Int},
    L::NTuple{D,T},
    specs::Vector{Tuple{Int,NTuple{D,Int}}},
    periodic_axes::NTuple{D,Bool},
    neumann_axes::NTuple{D,Bool},
    patches::Vector{_CartesianAMRPatch{D}},
    addresses::Vector{Tuple{Int,NTuple{D,Int}}},
    lower::Vector{NTuple{D,_CompositeQ}},
    upper::Vector{NTuple{D,_CompositeQ}},
    volumes::Vector{_CompositeQ},
    vertices::Vector{NTuple{D,_CompositeQ}},
    corners::Vector{Vector{Int}},
    rows::Vector{Vector{Pair{Int,_CompositeQ}}},
    masters::Vector{Int},
    free::Vector{Int},
    boundary::Vector{Int},
    gauge::Int,
    free_index::Vector{Int},
    faces::Vector{_CartesianAMRFace{D}},
    seams::Vector{_CartesianAMRSeam{D}},
    refined::Dict{Tuple{Int,NTuple{D,Int}},Int},
    leaf_index::Dict{Tuple{Int,NTuple{D,Int}},Int},
) where {D,T}
    build(original) = CartesianAMRHierarchy{D,T}(
        n,
        L,
        Tuple(specs),
        periodic_axes,
        neumann_axes,
        patches,
        addresses,
        lower,
        upper,
        volumes,
        vertices,
        corners,
        rows,
        masters,
        free,
        boundary,
        gauge,
        free_index,
        faces,
        seams,
        refined,
        leaf_index,
        original,
    )
    return build(deepcopy(build(nothing)))
end
_camr_parent(a) = (a[1] - 1, map(i -> i ÷ 2 + Int(isodd(i)), a[2]))
function _camr_children(a::Tuple{Int,NTuple{D,Int}}) where {D}
    level = Base.checked_add(a[1], 1)
    return [
        (level, ntuple(d -> Base.checked_add(Base.checked_mul(2, a[2][d]) - 1, b[d]), D)) for
        b in _camr_bits(Val(D))
    ]
end
function _camr_specs(n::NTuple{D,Int}, refinements) where {D}
    refinements isa Union{Tuple,AbstractVector} ||
        throw(ArgumentError("Cartesian refinements require a tuple or vector"))
    refinements isa AbstractVector && Base.require_one_based_indexing(refinements)
    result = Tuple{Int,NTuple{D,Int}}[]
    for record in refinements
        record isa Tuple &&
            length(record) == 2 &&
            record[1] isa Integer &&
            record[2] isa Tuple &&
            length(record[2]) == D &&
            all(i -> i isa Integer, record[2]) ||
            throw(ArgumentError("Cartesian refinement is (level, D-tuple of logical cell indices)"))
        0 <= record[1] <= typemax(Int) && all(i -> 0 < i <= typemax(Int), record[2]) ||
            throw(ArgumentError("Cartesian refinement indices must fit Int"))
        push!(result, (Int(record[1]), map(Int, record[2])))
    end
    sort!(result)
    length(unique(result)) == length(result) ||
        throw(ArgumentError("duplicate Cartesian refinement address"))
    maximum_level = isempty(result) ? 0 : result[end][1]
    denominators = NTuple{D,Int}[n]
    for level = 1:(isempty(result) ? 0 : Base.checked_add(maximum_level, 1))
        push!(denominators, map(i -> Base.checked_mul(2, i), denominators[end]))
    end
    seen = Set{Tuple{Int,NTuple{D,Int}}}()
    for a in result
        all(d -> a[2][d] <= denominators[a[1]+1][d], 1:D) ||
            throw(ArgumentError("Cartesian refinement outside its level"))
        (a[1] == 0 || _camr_parent(a) in seen) ||
            throw(ArgumentError("Cartesian refinement is missing an ancestor"))
        push!(seen, a)
    end
    return result, denominators
end
function _camr_bounds(a::Tuple{Int,NTuple{D,Int}}, L, denominators) where {D}
    h = ntuple(d -> _exact_rational(L[d]) / denominators[a[1]+1][d], D)
    lower = ntuple(d -> h[d] * (a[2][d] - 1), D)
    return lower, ntuple(d -> lower[d] + h[d], D)
end
function _camr_query_data(
    n::NTuple{D,Int},
    L::NTuple{D,T},
    refined::Dict{Tuple{Int,NTuple{D,Int}},Int},
    leaves::Dict{Tuple{Int,NTuple{D,Int}},Int},
    lo::NTuple{D,_CompositeQ},
    hi::NTuple{D,_CompositeQ};
    closed::Bool = false,
    roots::Union{Nothing,Vector{NTuple{D,Int}}} = nothing,
    segment::Union{Nothing,Tuple{NTuple{D,_CompositeQ},NTuple{D,_CompositeQ}}} = nothing,
) where {D,T<:Union{Float32,Float64}}
    any(d -> hi[d] < 0 || lo[d] > _exact_rational(L[d]) || lo[d] > hi[d], 1:D) && return Int[]
    ranges = ntuple(D) do d
        h = _exact_rational(L[d]) / n[d]
        low = max(zero(_CompositeQ), lo[d]) / h
        high = min(_exact_rational(L[d]), hi[d]) / h
        first = closed ? max(1, ceil(Int, low)) : min(n[d], floor(Int, low) + 1)
        last = closed ? min(n[d], floor(Int, high) + 1) : min(n[d], ceil(Int, high))
        first:last
    end
    out = Int[]
    function visit(a, lower, upper)
        intersects = all(
            d ->
                closed ? lo[d] <= upper[d] && hi[d] >= lower[d] :
                lo[d] < upper[d] && hi[d] > lower[d],
            1:D,
        )
        intersects || return nothing
        if segment !== nothing
            start, finish = segment
            first, last = zero(_CompositeQ), one(_CompositeQ)
            for d = 1:D
                delta = finish[d] - start[d]
                if iszero(delta)
                    lower[d] <= start[d] <= upper[d] || return nothing
                else
                    a0, a1 = (lower[d] - start[d]) / delta, (upper[d] - start[d]) / delta
                    first, last = max(first, min(a0, a1)), min(last, max(a0, a1))
                    first <= last || return nothing
                end
            end
        end
        if haskey(refined, a)
            middle = ntuple(d -> (lower[d] + upper[d]) / 2, D)
            for (child, bit) in zip(_camr_children(a), _camr_bits(Val(D)))
                l = ntuple(d -> iszero(bit[d]) ? lower[d] : middle[d], D)
                u = ntuple(d -> iszero(bit[d]) ? middle[d] : upper[d], D)
                visit(child, l, u)
            end
        else
            push!(out, leaves[a])
        end
        return nothing
    end
    function process_root(I)
        lower = ntuple(d -> _exact_rational(L[d]) * (I[d] - 1) / n[d], D)
        upper = ntuple(d -> _exact_rational(L[d]) * I[d] / n[d], D)
        visit((0, Tuple(I)), lower, upper)
        return nothing
    end
    if roots === nothing
        for I in CartesianIndices(ranges)
            process_root(I)
        end
    else
        for I in roots
            process_root(I)
        end
    end
    sort!(out)
    return out
end
_camr_query(mesh, lo, hi; closed = false) =
    _camr_query_data(mesh.nbase, mesh.L, mesh.refined, mesh.leaf_index, lo, hi; closed)
# The finest level of the cells.
_camr_depth(mesh::CartesianAMRHierarchy) =
    isempty(mesh.refinements) ? 0 : mesh.refinements[end][1] + 1

# The cell of the finest level, counted from zero, that holds a place on one axis. A place on an
# edge belongs to the cell above it, and the upper side of the box to the last cell.
function _camr_fine_cell(mesh, d, depth, x)
    cells = mesh.nbase[d] << depth
    return min(cells - 1, floor(Int, x * cells / _exact_rational(mesh.L[d])))
end
function _camr_fine_cell(mesh, d, depth, x::Union{Float32,Float64})
    # Two rounded operations change the quotient by less than the margin.
    quotient = Float64(x) * (mesh.nbase[d] << depth) / Float64(mesh.L[d])
    if _boris_accuracy_mode() && quotient < 0x1p50
        cell, margin = floor(quotient), 0x1p-48 * quotient
        quotient + margin < cell + 1 &&
            (iszero(cell) || cell + margin < quotient) &&
            return Int(cell)
    end
    return _camr_fine_cell(mesh, d, depth, _exact_rational(x))
end

_camr_extent(L, _) = _exact_rational(L)
_camr_extent(L, ::Union{Float32,Float64}) = L

function _camr_locate(mesh::CartesianAMRHierarchy{D}, x; trace = false) where {D}
    all(1:D) do d
        upper = _camr_extent(mesh.L[d], x[d])
        trace && return 0 <= x[d] <= upper
        return mesh.periodic_axes[d] ? 0 <= x[d] < upper : 0 < x[d] < upper
    end || throw(ArgumentError("Cartesian point is outside its admitted physical box"))
    depth = _camr_depth(mesh)
    cell = ntuple(d -> _camr_fine_cell(mesh, d, depth, x[d]), Val(D))
    for level = 0:depth
        address = (level, map(i -> (i >> (depth - level)) + 1, cell))
        leaf = get(mesh.leaf_index, address, 0)
        iszero(leaf) || return leaf
    end
    throw(ArgumentError("Cartesian hierarchy has no cell at a point of its box"))
end
function _camr_row(corners, rows, lower, upper, x)
    D = length(lower)
    result = Dict{Int,_CompositeQ}()
    for (raw, bit) in zip(corners, _camr_bits(Val(D)))
        value = prod(
            d ->
                iszero(bit[d]) ? (upper[d] - x[d]) / (upper[d] - lower[d]) :
                (x[d] - lower[d]) / (upper[d] - lower[d]),
            1:D,
        )
        iszero(value) && continue
        for (master, coefficient) in rows[raw]
            result[master] = get(result, master, zero(_CompositeQ)) + value * coefficient
        end
    end
    return sort!([i => value for (i, value) in result if !iszero(value)]; by = first)
end
# Read only. The multiaffine basis is exactly a Kronecker delta at
# a leaf corner. A hanging point in a coarse trace still needs the
# interpolated row. Constraint construction always owns its result.
function _camr_trace(corners, rows, lower, upper, x)
    index = 1
    for d in eachindex(lower)
        if x[d] == upper[d]
            index += 1 << (d - 1)
        elseif x[d] != lower[d]
            return _camr_row(corners, rows, lower, upper, x)
        end
    end
    return rows[corners[index]]
end

function _camr_leaf_addresses(n::NTuple{D,Int}, specs::Vector{Tuple{Int,NTuple{D,Int}}}) where {D}
    refined = Dict{Tuple{Int,NTuple{D,Int}},Int}(a => k + 1 for (k, a) in enumerate(specs))
    patchcells = Vector{Vector{Tuple{Int,NTuple{D,Int}}}}()
    push!(patchcells, [(0, I) for I in _camr_indices(n)])
    for a in specs
        push!(patchcells, _camr_children(a))
    end
    total = 0
    addresses = Tuple{Int,NTuple{D,Int}}[]
    for cells in patchcells
        total = Base.checked_add(total, length(cells))
        for a in cells
            haskey(refined, a) || push!(addresses, a)
        end
    end
    Base.checked_add(total, 1)
    return refined, patchcells, addresses
end

function _camr_layout(
    n::NTuple{D,Int},
    L::NTuple{D,T},
    specs::Vector{Tuple{Int,NTuple{D,Int}}},
    denominators::Vector{NTuple{D,Int}},
    periodic_axes::NTuple{D,Bool},
    neumann_axes::NTuple{D,Bool},
) where {D,T}
    refined, patchcells, addresses = _camr_leaf_addresses(n, specs)
    # In each axis the exact lower bound is a positive constant times
    # the index on the finest lattice. Its denominator already fits Int.
    depth = length(denominators) - 1
    function leaf_order(a)
        level, index = a
        return map(i -> (i - 1) << (depth - level), index), level
    end
    sort!(addresses; by = leaf_order)
    leaf_index = Dict(a => k for (k, a) in enumerate(addresses))
    lower, upper = NTuple{D,_CompositeQ}[], NTuple{D,_CompositeQ}[]
    for a in addresses
        l, u = _camr_bounds(a, L, denominators)
        push!(lower, l)
        push!(upper, u)
    end
    volumes = [prod(d -> upper[k][d] - lower[k][d], 1:D) for k in eachindex(addresses)]
    sum(volumes; init = zero(_CompositeQ)) == prod(_exact_rational, L) ||
        throw(ArgumentError("Cartesian valid volume does not cover its box"))
    patches = _CartesianAMRPatch{D}[]
    for (k, cells) in enumerate(patchcells)
        parent = k == 1 ? 0 : (specs[k-1][1] == 0 ? 1 : refined[_camr_parent(specs[k-1])])
        covered = [haskey(refined, a) for a in cells]
        push!(
            patches,
            _CartesianAMRPatch(
                parent,
                cells[1][1],
                cells,
                map(!, covered),
                covered,
                [get(leaf_index, a, 0) for a in cells],
            ),
        )
    end
    query(lo, hi) = _camr_query_data(n, L, refined, leaf_index, lo, hi; closed = true)
    faces = _CartesianAMRFace{D}[]
    for k in eachindex(addresses)
        for j in query(lower[k], upper[k])
            abs(addresses[k][1] - addresses[j][1]) <= 1 ||
                throw(ArgumentError("Cartesian face/edge/corner neighbors violate 2:1 balance"))
        end
        for d = 1:D
            area = prod(j -> j == d ? one(_CompositeQ) : upper[k][j] - lower[k][j], 1:D)
            if iszero(lower[k][d])
                lo = lower[k]
                hi = ntuple(j -> j == d ? lo[j] : upper[k][j], D)
                push!(faces, _CartesianAMRFace(d, 0, k, lo, hi, area))
            end
            if upper[k][d] == _exact_rational(L[d])
                hi = upper[k]
                lo = ntuple(j -> j == d ? hi[j] : lower[k][j], D)
                push!(faces, _CartesianAMRFace(d, k, 0, lo, hi, area))
            else
                lo = ntuple(j -> j == d ? upper[k][j] : lower[k][j], D)
                for j in query(lo, upper[k])
                    lower[j][d] == upper[k][d] || continue
                    l = ntuple(c -> max(lo[c], lower[j][c]), D)
                    u = ntuple(c -> min(upper[k][c], upper[j][c]), D)
                    all(c -> c == d || l[c] < u[c], 1:D) || continue
                    a = prod(c -> c == d ? one(_CompositeQ) : u[c] - l[c], 1:D)
                    push!(faces, _CartesianAMRFace(d, k, j, l, u, a))
                end
            end
        end
    end
    seams = _CartesianAMRSeam{D}[]
    if any(periodic_axes)
        for k in eachindex(addresses)
            for (lo, hi) in _camr_contact_images(L, periodic_axes, lower[k], upper[k])
                for j in query(lo, hi)
                    abs(addresses[k][1] - addresses[j][1]) <= 1 || throw(
                        ArgumentError(
                            "Cartesian periodic face/edge/corner neighbors violate 2:1 balance",
                        ),
                    )
                end
            end
            for d = 1:D
                periodic_axes[d] || continue
                upper[k][d] == _exact_rational(L[d]) || continue
                lo = ntuple(j -> j == d ? zero(_CompositeQ) : lower[k][j], D)
                hi = ntuple(j -> j == d ? zero(_CompositeQ) : upper[k][j], D)
                for j in query(lo, hi)
                    iszero(lower[j][d]) || continue
                    l = ntuple(
                        c -> c == d ? _exact_rational(L[d]) : max(lower[k][c], lower[j][c]),
                        D,
                    )
                    u = ntuple(
                        c -> c == d ? _exact_rational(L[d]) : min(upper[k][c], upper[j][c]),
                        D,
                    )
                    all(c -> c == d || l[c] < u[c], 1:D) || continue
                    area = prod(c -> c == d ? one(_CompositeQ) : u[c] - l[c], 1:D)
                    push!(
                        seams,
                        _CartesianAMRSeam(d, k, j, l, u, area, ntuple(c -> Int(c == d), D)),
                    )
                end
            end
        end
    end
    points = NTuple{D,_CompositeQ}[]
    for k in eachindex(addresses), bit in _camr_bits(Val(D))
        push!(points, ntuple(d -> iszero(bit[d]) ? lower[k][d] : upper[k][d], D))
    end
    vertices = sort!(unique(points))
    Base.checked_add(length(vertices), 1)
    rawindex = Dict(v => k for (k, v) in enumerate(vertices))
    corners = [
        [
            rawindex[ntuple(d -> iszero(bit[d]) ? lower[k][d] : upper[k][d], D)] for
            bit in _camr_bits(Val(D))
        ] for k in eachindex(addresses)
    ]
    if any(periodic_axes)
        vertices_p = vertices::Vector{NTuple{D,_CompositeQ}}
        corners_p = corners::Vector{Vector{Int}}
        rows, masters = _camr_periodic_constraints(
            L,
            periodic_axes,
            denominators,
            vertices_p,
            corners_p,
            lower,
            upper,
            addresses,
            query,
        )
    else
        owners = zeros(Int, length(vertices))
        for (v, x) in enumerate(vertices)
            candidates = [
                k for k in query(x, x) if any(d -> x[d] != lower[k][d] && x[d] != upper[k][d], 1:D)
            ]
            isempty(candidates) || (owners[v] = first(sort!(candidates; by = k -> addresses[k])))
        end
        masters = findall(iszero, owners)
        masterindex = zeros(Int, length(vertices))
        for (i, raw) in enumerate(masters)
            masterindex[raw] = i
        end
        births = [
            first(
                level for level = 0:length(denominators)-1 if all(
                    d ->
                        denominator(x[d] * denominators[level+1][d] / _exact_rational(L[d])) == 1,
                    1:D,
                )
            ) for x in vertices
        ]
        rows = [Pair{Int,_CompositeQ}[] for _ in vertices]
        visiting = falses(length(vertices))
        function expand(v)
            isempty(rows[v]) || return rows[v]
            visiting[v] && throw(ArgumentError("cyclic Cartesian hanging constraint"))
            visiting[v] = true
            if iszero(owners[v])
                rows[v] = [masterindex[v] => one(_CompositeQ)]
            else
                k = owners[v]
                for raw in corners[k]
                    births[raw] < births[v] || throw(
                        ArgumentError(
                            "Cartesian hanging dependency does not lower vertex birth level",
                        ),
                    )
                    expand(raw)
                end
                rows[v] = _camr_row(corners[k], rows, lower[k], upper[k], vertices[v])
            end
            visiting[v] = false
            all(pair -> pair.second >= 0, rows[v]) &&
                sum(last, rows[v]; init = zero(_CompositeQ)) == 1 ||
                throw(ArgumentError("Cartesian constraint lost positive partition of unity"))
            return rows[v]
        end
        foreach(expand, eachindex(vertices))
        for (v, x) in enumerate(vertices), k in query(x, x)
            isequal(rows[v], _camr_trace(corners[k], rows, lower[k], upper[k], x)) ||
                throw(ArgumentError("Cartesian edge/corner constraint trace mismatch"))
        end
    end
    bits = _camr_bits(Val(D))
    for face in faces
        if face.left > 0 && face.right > 0
            for bit in bits
                # Both normal coordinates coincide on this face.
                iszero(bit[face.axis]) || continue
                x = ntuple(d -> iszero(bit[d]) ? face.lower[d] : face.upper[d], D)
                left = _camr_trace(corners[face.left], rows, lower[face.left], upper[face.left], x)
                right =
                    _camr_trace(corners[face.right], rows, lower[face.right], upper[face.right], x)
                isequal(left, right) ||
                    throw(ArgumentError("Cartesian coarse/fine face trace mismatch"))
            end
        end
    end
    for seam in seams, bit in bits
        iszero(bit[seam.axis]) || continue
        x = ntuple(d -> iszero(bit[d]) ? seam.lower[d] : seam.upper[d], D)
        y = ntuple(d -> x[d] - seam.shift[d] * _exact_rational(L[d]), D)
        left = _camr_trace(corners[seam.left], rows, lower[seam.left], upper[seam.left], x)
        right = _camr_trace(corners[seam.right], rows, lower[seam.right], upper[seam.right], y)
        isequal(left, right) ||
            throw(ArgumentError("Cartesian translated periodic face trace mismatch"))
    end
    lengths = map(_exact_rational, L)
    grounded_axes = map((p, n) -> !(p || n), periodic_axes, neumann_axes)
    on_grounded_face(x) = any(d -> grounded_axes[d] && (iszero(x[d]) || x[d] == lengths[d]), 1:D)
    boundary = [i for (i, raw) in enumerate(masters) if on_grounded_face(vertices[raw])]
    boundaryset = Set(boundary)
    gauge = if any(grounded_axes)
        0
    else
        origin = rawindex[ntuple(_ -> zero(_CompositeQ), D)]
        row = rows[origin]
        length(row) == 1 && isone(only(row).second) ||
            throw(ArgumentError("Cartesian origin gauge is not an independent master"))
        only(row).first
    end
    free = [i for i in eachindex(masters) if !(i in boundaryset) && i != gauge]
    isempty(free) && throw(ArgumentError("Cartesian hierarchy has no free potential"))
    free_index = zeros(Int, length(masters))
    for (i, master) in enumerate(free)
        free_index[master] = i
    end
    for (v, x) in enumerate(vertices)
        if on_grounded_face(x)
            all(pair -> pair.first in boundaryset, rows[v]) ||
                throw(ArgumentError("Cartesian boundary constraint uses an interior master"))
        end
    end
    # The wrapped and unwrapped branches meet here. Explicit assertions keep
    # the generated constructor's concrete field types visible to inference;
    # closures in the unwrapped branch otherwise box `rows` and `masters`.
    patches_t = patches::Vector{_CartesianAMRPatch{D}}
    addresses_t = addresses::Vector{Tuple{Int,NTuple{D,Int}}}
    lower_t = lower::Vector{NTuple{D,_CompositeQ}}
    upper_t = upper::Vector{NTuple{D,_CompositeQ}}
    volumes_t = volumes::Vector{_CompositeQ}
    vertices_t = vertices::Vector{NTuple{D,_CompositeQ}}
    corners_t = corners::Vector{Vector{Int}}
    rows_t = rows::Vector{Vector{Pair{Int,_CompositeQ}}}
    masters_t = masters::Vector{Int}
    free_t = free::Vector{Int}
    boundary_t = boundary::Vector{Int}
    gauge_t = gauge::Int
    free_index_t = free_index::Vector{Int}
    faces_t = faces::Vector{_CartesianAMRFace{D}}
    seams_t = seams::Vector{_CartesianAMRSeam{D}}
    refined_t = refined::Dict{Tuple{Int,NTuple{D,Int}},Int}
    leaf_index_t = leaf_index::Dict{Tuple{Int,NTuple{D,Int}},Int}
    return _camr_hierarchy(
        n,
        L,
        specs,
        periodic_axes,
        neumann_axes,
        patches_t,
        addresses_t,
        lower_t,
        upper_t,
        volumes_t,
        vertices_t,
        corners_t,
        rows_t,
        masters_t,
        free_t,
        boundary_t,
        gauge_t,
        free_index_t,
        faces_t,
        seams_t,
        refined_t,
        leaf_index_t,
    )
end
"""
    CartesianAMRHierarchy(nbase, L, refinements=(); periodic=false, neumann=false)

Balanced 2D/3D dyadic hierarchy. Boolean or per-axis Boolean masks select periodic
axes and pairs of homogeneous Neumann field faces. The masks must be disjoint.
The remaining axes use grounded faces in the composite electrostatic model.
"""
function CartesianAMRHierarchy(
    nbase::NTuple{D,Integer},
    L::NTuple{D,T},
    refinements = ();
    periodic::Union{Bool,NTuple{D,Bool}} = false,
    neumann::Union{Bool,NTuple{D,Bool}} = false,
) where {D,T<:Union{Float32,Float64}}
    D in (2, 3) || throw(ArgumentError("Cartesian AMR requires D=2 or D=3"))
    all(i -> 2 <= i < typemax(Int), nbase) ||
        throw(ArgumentError("Cartesian base counts must be >=2 and fit node indices"))
    all(x -> isfinite(x) && _stored_positive(x), L) ||
        throw(ArgumentError("Cartesian lengths must be finite positive original IEEE values"))
    n = map(Int, nbase)
    specs, denominators = _camr_specs(n, refinements)
    periodic_axes = periodic isa Bool ? ntuple(_ -> periodic::Bool, D) : periodic
    neumann_axes = neumann isa Bool ? ntuple(_ -> neumann::Bool, D) : neumann
    any(map(&, periodic_axes, neumann_axes)) &&
        throw(ArgumentError("Cartesian periodic and Neumann axes must be disjoint"))
    return _camr_layout(n, L, specs, denominators, periodic_axes, neumann_axes)
end
_camr_has_gauge(mesh) = !iszero(mesh.gauge)
_camr_grounded_axis(mesh, d) = !(mesh.periodic_axes[d] || mesh.neumann_axes[d])
_camr_rebuild(mesh, refinements = mesh.refinements) = CartesianAMRHierarchy(
    mesh.nbase,
    mesh.L,
    refinements;
    periodic = mesh.periodic_axes,
    neumann = mesh.neumann_axes,
)
"""
    cartesian_amr_patch_ghosts(mesh::CartesianAMRHierarchy, patch; layers=1)

Return the ghost shell of the numbered patch at its level, in logical index
order. Each cell gives `index`, exact physical `lower` and `upper` corners,
`periodic_shift` (periods by which the cell is displaced from its physical
image), `exterior` (-1 for the lower physical boundary, +1 for the upper,
and zero otherwise), and `sources` (local physical leaf index => exact
volume fraction). Interior and periodic cells have source fractions summing
to one. Exterior cells carry the crossed faces and no sources. The shell is
derived from the current valid leaves; covered cells never supply ghost data.
"""
function cartesian_amr_patch_ghosts(
    mesh::CartesianAMRHierarchy,
    patch::Integer;
    layers::Integer = 1,
)
    _camr_validate(mesh)
    return _camr_patch_ghosts(mesh, patch, layers)
end

function _camr_patch_ghosts(mesh::CartesianAMRHierarchy{D}, patch, layers) where {D}
    1 <= patch <= length(mesh.patches) ||
        throw(ArgumentError("Cartesian ghost patch index is invalid"))
    0 <= layers <= typemax(Int) ||
        throw(ArgumentError("Cartesian ghost layers must be nonnegative and fit Int"))
    result = _CartesianAMRGhostCell{D}[]
    iszero(layers) && return result
    width = Int(layers)
    p = mesh.patches[Int(patch)]
    low, high = first(p.cells)[2], last(p.cells)[2]
    counts = map(n -> Base.checked_mul(n, one(Int) << p.level), mesh.nbase)
    lengths = map(_exact_rational, mesh.L)
    dx = map(/, lengths, counts)
    # These ranges are bounded before iterating even when several widths or
    # axis extents are large enough that their product would overflow.
    expanded = ntuple(Val(D)) do d
        Base.checked_add(high[d] - low[d] + 1, Base.checked_mul(2, width))
        (low[d]-width):Base.checked_add(high[d], width)
    end
    foldl(Base.checked_mul, map(length, expanded); init = 1)
    # Assign a corner or edge to the first axis on which it is outside the
    # patch. Disjoint rectangular strips enumerate the shell only.
    for axis = 1:D, side = 1:2
        strip =
            side == 1 ? (first(expanded[axis]):(low[axis]-1)) :
            ((high[axis]+1):last(expanded[axis]))
        ranges = ntuple(Val(D)) do d
            d < axis && return low[d]:high[d]
            d == axis && return strip
            return expanded[d]
        end
        for cell in CartesianIndices(ranges)
            push!(result, _camr_ghost_cell(mesh, Tuple(cell), counts, lengths, dx))
        end
    end
    sort!(result; by = cell -> reverse(cell.index))
    return result
end

function _camr_ghost_cell(mesh::CartesianAMRHierarchy{D}, index, counts, lengths, dx) where {D}
    shift = ntuple(d -> mesh.periodic_axes[d] ? fld(index[d] - 1, counts[d]) : 0, Val(D))
    exterior = ntuple(Val(D)) do d
        mesh.periodic_axes[d] && return 0
        return index[d] < 1 ? -1 : Int(index[d] > counts[d])
    end
    lo = ntuple(d -> (index[d] - 1) * dx[d], Val(D))
    hi = ntuple(d -> lo[d] + dx[d], Val(D))
    sources = Pair{Int,_CompositeQ}[]
    if all(iszero, exterior)
        physical_lo = ntuple(d -> lo[d] - shift[d] * lengths[d], Val(D))
        physical_hi = ntuple(d -> physical_lo[d] + dx[d], Val(D))
        volume = prod(dx)
        for leaf in _camr_query(mesh, physical_lo, physical_hi)
            overlap = prod(1:D) do d
                min(physical_hi[d], mesh.upper[leaf][d]) - max(physical_lo[d], mesh.lower[leaf][d])
            end
            overlap > 0 || error("Cartesian ghost query returned a zero-volume leaf intersection")
            push!(sources, leaf => overlap / volume)
        end
        sum(last, sources; init = zero(_CompositeQ)) == 1 || throw(
            ArgumentError("Cartesian ghost cell is not covered exactly once by physical leaves"),
        )
    end
    return _CartesianAMRGhostCell(index, lo, hi, shift, exterior, sources)
end

function _camr_record(mesh)
    patch(p) = (p.parent, p.level, p.cells, p.valid, p.covered, p.leaves)
    face(f) = (f.axis, f.left, f.right, f.lower, f.upper, f.area)
    seam(f) = (f.axis, f.left, f.right, f.lower, f.upper, f.area, f.shift)
    return (
        mesh.nbase,
        mesh.L,
        mesh.refinements,
        mesh.periodic,
        mesh.periodic_axes,
        mesh.neumann_axes,
        map(patch, mesh.patches),
        mesh.addresses,
        mesh.lower,
        mesh.upper,
        mesh.volumes,
        mesh.vertices,
        mesh.corners,
        mesh.rows,
        mesh.masters,
        mesh.free,
        mesh.boundary,
        mesh.gauge,
        mesh.free_index,
        map(face, mesh.faces),
        map(seam, mesh.seams),
        mesh.refined,
        mesh.leaf_index,
    )
end
function _camr_validate(mesh::CartesianAMRHierarchy)
    expected = mesh.original === nothing ? _camr_rebuild(mesh) : mesh.original
    isequal(_camr_record(mesh), _camr_record(expected)) ||
        throw(ArgumentError("Cartesian AMR derived geometry/constraint cache changed"))
    return nothing
end
function _camr_arrays(mesh)
    arrays = Any[
        mesh.patches,
        mesh.addresses,
        mesh.lower,
        mesh.upper,
        mesh.volumes,
        mesh.vertices,
        mesh.corners,
        mesh.rows,
        mesh.masters,
        mesh.free,
        mesh.boundary,
        mesh.free_index,
        mesh.faces,
        mesh.seams,
    ]
    append!(arrays, mesh.corners)
    append!(arrays, mesh.rows)
    for p in mesh.patches
        append!(arrays, (p.cells, p.valid, p.covered, p.leaves))
    end
    return arrays
end

# Root-cell ray traversal plus exact slab pruning at every refined tree node.
function _camr_segment(mesh::CartesianAMRHierarchy{D}, x, y) where {D}
    parameters = _CompositeQ[0, 1]
    for d = 1:D
        delta = y[d] - x[d]
        iszero(delta) && continue
        scale = mesh.nbase[d] / _exact_rational(mesh.L[d])
        first = max(1, ceil(Int, min(x[d], y[d]) * scale))
        last = min(mesh.nbase[d] - 1, floor(Int, max(x[d], y[d]) * scale))
        for j = first:last
            push!(parameters, (j / scale - x[d]) / delta)
        end
    end
    sort!(unique!(parameters))
    samples = copy(parameters)
    append!(samples, [(parameters[i] + parameters[i+1]) / 2 for i = 1:length(parameters)-1])
    roots = Set{NTuple{D,Int}}()
    for parameter in samples
        point = ntuple(d -> x[d] + parameter * (y[d] - x[d]), D)
        ranges = ntuple(
            d -> begin
                coordinate = point[d] * mesh.nbase[d] / _exact_rational(mesh.L[d])
                max(1, ceil(Int, coordinate)):min(mesh.nbase[d], floor(Int, coordinate) + 1)
            end,
            D,
        )
        for I in CartesianIndices(ranges)
            push!(roots, Tuple(I))
        end
    end
    lo, hi = ntuple(d -> min(x[d], y[d]), D), ntuple(d -> max(x[d], y[d]), D)
    return _camr_query_data(
        mesh.nbase,
        mesh.L,
        mesh.refined,
        mesh.leaf_index,
        lo,
        hi;
        closed = true,
        roots = sort!(collect(roots)),
        segment = (x, y),
    )
end

# Opposite face/edge/corner images of a touching leaf or point. The caller's
# canonical tree query only visits physical overlaps of these translated boxes.
function _camr_contact_images(
    L::NTuple{D},
    periodic_axes::NTuple{D,Bool},
    lo::NTuple{D,_CompositeQ},
    hi::NTuple{D,_CompositeQ},
) where {D}
    result = Tuple{NTuple{D,_CompositeQ},NTuple{D,_CompositeQ}}[]
    for bit in _camr_bits(Val(D))
        shift = ntuple(D) do d
            (!periodic_axes[d] || iszero(bit[d])) && return 0
            iszero(lo[d]) && return 1
            return hi[d] == _exact_rational(L[d]) ? -1 : 0
        end
        all(iszero, shift) && continue
        any(d -> !iszero(bit[d]) && iszero(shift[d]), 1:D) && continue
        push!(
            result,
            (
                ntuple(d -> lo[d] + shift[d] * _exact_rational(L[d]), D),
                ntuple(d -> hi[d] + shift[d] * _exact_rational(L[d]), D),
            ),
        )
    end
    return result
end
function _camr_neighbors(mesh, lo, hi)
    result = _camr_query(mesh, lo, hi; closed = true)
    if any(mesh.periodic_axes)
        for (l, u) in _camr_contact_images(mesh.L, mesh.periodic_axes, lo, hi)
            append!(result, _camr_query(mesh, l, u; closed = true))
        end
    end
    return sort!(unique!(result))
end
function _camr_periodic_constraints(
    L::NTuple{D,T},
    periodic_axes::NTuple{D,Bool},
    denominators::Vector{NTuple{D,Int}},
    vertices::Vector{NTuple{D,_CompositeQ}},
    corners::Vector{Vector{Int}},
    lower::Vector{NTuple{D,_CompositeQ}},
    upper::Vector{NTuple{D,_CompositeQ}},
    addresses::Vector{Tuple{Int,NTuple{D,Int}}},
    query,
) where {D,T<:Union{Float32,Float64}}
    lengths = map(_exact_rational, L)
    canonical = [ntuple(d -> periodic_axes[d] ? mod(x[d], lengths[d]) : x[d], D) for x in vertices]
    points = sort!(unique(canonical))
    indices = Dict(x => i for (i, x) in enumerate(points))
    classes = [indices[x] for x in canonical]
    representatives = zeros(Int, length(points))
    for (raw, c) in enumerate(classes)
        iszero(representatives[c]) && (representatives[c] = raw)
    end
    owners = zeros(Int, length(points))
    locations = copy(points)
    incident = [Tuple{Int,NTuple{D,_CompositeQ}}[] for _ in points]
    bits = _camr_bits(Val(D))
    for (c, x) in enumerate(points)
        # Enumerate the at most 2^D boundary images explicitly. A tuple of
        # heterogeneous per-axis choices sent through Iterators.product boxes
        # the image tuple and dominates JET's inference tree for this builder.
        for bit in bits
            any(d -> !iszero(bit[d]) && !(periodic_axes[d] && iszero(x[d])), 1:D) && continue
            position = ntuple(d -> iszero(bit[d]) ? x[d] : lengths[d], D)
            for k in query(position, position)
                push!(incident[c], (k, position))
            end
        end
        hanging = [
            entry for entry in incident[c] if any(
                d -> entry[2][d] != lower[entry[1]][d] && entry[2][d] != upper[entry[1]][d],
                1:D,
            )
        ]
        if !isempty(hanging)
            k, position = first(sort!(hanging; by = entry -> (addresses[entry[1]], entry[2])))
            owners[c], locations[c] = k, position
        end
    end
    masterclasses = findall(iszero, owners)
    masters = representatives[masterclasses]
    masterindex = zeros(Int, length(points))
    for (i, c) in enumerate(masterclasses)
        masterindex[c] = i
    end
    births = [
        first(
            level for level = 0:length(denominators)-1 if all(
                d -> denominator(x[d] * denominators[level+1][d] / _exact_rational(L[d])) == 1,
                1:D,
            )
        ) for x in points
    ]
    rows = [Pair{Int,_CompositeQ}[] for _ in points]
    visiting = falses(length(points))
    function expand(c)
        isempty(rows[c]) || return rows[c]
        visiting[c] && throw(ArgumentError("cyclic periodic Cartesian hanging constraint"))
        visiting[c] = true
        if iszero(owners[c])
            rows[c] = [masterindex[c] => one(_CompositeQ)]
        else
            k = owners[c]
            classcorners = classes[corners[k]]
            for other in classcorners
                births[other] < births[c] || throw(
                    ArgumentError("periodic hanging dependency does not lower vertex birth level"),
                )
                expand(other)
            end
            rows[c] = _camr_row(classcorners, rows, lower[k], upper[k], locations[c])
        end
        visiting[c] = false
        all(pair -> pair.second >= 0, rows[c]) &&
            sum(last, rows[c]; init = zero(_CompositeQ)) == 1 ||
            throw(ArgumentError("periodic constraint lost positive partition"))
        return rows[c]
    end
    foreach(expand, eachindex(points))
    rawrows = [copy(rows[c]) for c in classes]
    for c in eachindex(points), (k, position) in incident[c]
        isequal(rows[c], _camr_trace(corners[k], rawrows, lower[k], upper[k], position)) ||
            throw(ArgumentError("periodic incident edge/corner trace mismatch"))
    end
    return rawrows, masters
end
