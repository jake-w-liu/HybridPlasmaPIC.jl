struct _AdaptiveCompositeSource
    total::Vector{_CompositeQ}
    inside::Vector{_CompositeQ}
    tail::Vector{_CompositeQ}
    background::Vector{_CompositeQ}
    strata::Vector{_CompositeQ}
end
struct _AdaptiveCompositeCrossing{D}
    population::Int
    particle::Int
    parameter::_CompositeQ
    from::Int
    to::Int
    axes::NTuple{D,Bool}
end
_acc_strata(::Val{D}) where {D} = [ntuple(d -> (k ÷ (3^(d - 1))) % 3 - 1, D) for k = 0:(3^D-1)]
# The integrals of one cloud over one cell of an axis: of the functions that fall and rise along the
# cell, and of the direction in which its images move. `interior` leaves out what lies behind a
# grounded wall. On other axes it is the same pair as `full`.
struct _CompositeCellMoments
    full::NTuple{2,BigInt}
    interior::NTuple{2,BigInt}
    mass::BigInt
end
function _CompositeCellMoments(grounded::Bool)
    interior = (BigInt(), BigInt())
    return _CompositeCellMoments(grounded ? (BigInt(), BigInt()) : interior, interior, BigInt())
end

# The present cloud on one axis. `low` and `high` bound the cells of the finest level that it
# touches, and a cloud across a periodic side keeps its place beyond that side. `cells` holds the
# moments of `count` cells, which `keys` name by their level and first cell of the finest level.
mutable struct _CompositeCloudPlace
    const center::BigInt
    const mirror::BigInt
    mirrored::Bool
    cut::Bool
    low::Int
    high::Int
    count::Int
    const keys::Vector{NTuple{2,Int}}
    const cells::Vector{_CompositeCellMoments}
    _CompositeCloudPlace(keys::Vector{NTuple{2,Int}}, cells::Vector{_CompositeCellMoments}) =
        new(BigInt(), BigInt(), false, false, 0, 0, 0, keys, cells)
end

# The clouds of one axis in integers. Every length is a multiple of 1/(odd * 2^power), and every
# moment a multiple of 1/unit with unit = 6 half_width² cell, where `cell` is the width of a base
# cell. Sums over cells and particles thus need no common divisor until they are complete.
struct _CompositeCloudAxis
    integers::_YeeCloudIntegers
    side::Symbol
    narrow::Bool # A cell sees one image of the cloud, or the cloud and one mirror image.
    depth::Int
    fine::BigInt # the width of a cell of the finest level
    extent::BigInt
    ramp::BigInt # 3 cell
    place::_CompositeCloudPlace
    scratch::NTuple{6,BigInt}
end

function _CompositeCloudAxis(mesh, d, cloud, positions)
    side = _camr_grounded_axis(mesh, d) ? :grounded : mesh.periodic_axes[d] ? :periodic : :insulated
    cells, depth = mesh.nbase[d], _camr_depth(mesh)
    extent, width = _exact_rational(mesh.L[d]), _exact_rational(cloud.half_width)
    fine = extent / (cells << depth)
    common =
        foldl(_yee_common_denominator, positions; init = lcm(denominator(fine), denominator(width)))
    power = trailing_zeros(common)
    cell, half_width = numerator(fine * common) << depth, numerator(width * common)
    slope = 6 * half_width^2
    integers = _YeeCloudIntegers(
        cells,
        common >> power,
        power,
        cell,
        half_width,
        slope,
        slope * cell,
        (BigInt(), BigInt()),
    )
    keys, moments = NTuple{2,Int}[], _CompositeCellMoments[]
    place = _CompositeCloudPlace(keys, moments)
    return _CompositeCloudAxis(
        integers,
        side,
        side === :grounded || 2width + extent / cells <= extent,
        depth,
        numerator(fine * common),
        numerator(extent * common),
        3cell,
        place,
        ntuple(_ -> BigInt(), Val(6)),
    )
end

# The clouds of particles on all axes, and the leaves below the present one with their moments.
struct _CompositeClouds{D}
    axes::NTuple{D,_CompositeCloudAxis}
    bits::Vector{NTuple{D,Int}}
    unit::BigInt
    leaves::Vector{Tuple{Int,NTuple{D,Int}}}
    pending::Vector{Tuple{Int,NTuple{D,Int}}}
end
# `positions` holds all positions on each axis that the clouds will take.
function _CompositeClouds(mesh::CartesianAMRHierarchy{D}, clouds, positions) where {D}
    axes = ntuple(d -> _CompositeCloudAxis(mesh, d, clouds[d], positions[d]), Val(D))
    Cell = Tuple{Int,NTuple{D,Int}}
    unit = prod(axis -> axis.integers.unit, axes)
    return _CompositeClouds{D}(axes, _camr_bits(Val(D)), unit, Cell[], Cell[])
end

function _acc_place!(axis::_CompositeCloudAxis, x)
    mpz = Base.GMP.MPZ
    cloud, place = axis.integers, axis.place
    lower, upper = axis.scratch
    _yee_cloud_integer!(place.center, x, cloud)
    mpz.sub!(lower, place.center, cloud.half_width)
    mpz.add!(upper, place.center, cloud.half_width)
    below, above = signbit(lower), upper > axis.extent
    place.count = 0
    place.cut = axis.side === :grounded && (below || above)
    place.mirrored = axis.side === :insulated && axis.narrow && (below || above)
    if place.mirrored
        mpz.neg!(place.mirror, place.center)
        below || mpz.add!(mpz.add!(place.mirror, axis.extent), axis.extent)
    end
    if !axis.narrow
        place.low, place.high = typemin(Int), typemax(Int)
        return nothing
    end
    if axis.side !== :periodic
        below && mpz.set_si!(lower, 0)
        above && mpz.set!(upper, axis.extent)
    end
    place.low = Int(mpz.fdiv_q!(lower, axis.fine))
    place.high = Int(mpz.cdiv_q!(upper, axis.fine))
    return nothing
end

# The base cells below the cloud, counted from zero and on across a periodic side. A narrow cloud
# meets each of them once.
function _acc_roots(axis::_CompositeCloudAxis)
    axis.narrow || return 0:(axis.integers.cells-1)
    return (axis.place.low>>axis.depth):((axis.place.high-1)>>axis.depth)
end
@inline _acc_touches(axis::_CompositeCloudAxis, first::Int, width::Int) =
    first < axis.place.high && first + width > axis.place.low

# `_yee_cloud_primitives(t, half_width)[2]`, the charge below `t`, in these units.
function _acc_cloud_P!(out::BigInt, t::BigInt, axis::_CompositeCloudAxis)
    mpz = Base.GMP.MPZ
    cloud = axis.integers
    edge = cloud.scratch[1]
    mpz.add!(edge, t, cloud.half_width)
    (signbit(edge) || iszero(edge)) && return mpz.set_si!(out, 0)
    t >= cloud.half_width && return mpz.set!(out, cloud.unit)
    rising = signbit(t) || iszero(t)
    rising || mpz.sub!(edge, cloud.half_width, t)
    mpz.mul!(out, edge, edge)
    mpz.mul!(out, axis.ramp)
    rising || mpz.sub!(out, cloud.unit, out)
    return out
end

# Add the moments of a cloud at `center` over the cell between two edges of the finest level.
function _acc_add_image!(
    moments::_CompositeCellMoments,
    axis::_CompositeCloudAxis,
    center::BigInt,
    level::Int,
    edges::NTuple{2,Int},
    mirrored::Bool,
)
    mpz = Base.GMP.MPZ
    lower, upper, left, right, area, other = axis.scratch
    falling, rising = moments.interior
    mpz.sub!(lower, center, _mul_int64!(lower, axis.fine, edges[1]))
    mpz.sub!(upper, center, _mul_int64!(upper, axis.fine, edges[2]))
    # The charge below a place averages to `area` over the cell.
    _yee_cloud_R!(area, lower, axis.integers)
    mpz.sub!(area, _yee_cloud_R!(other, upper, axis.integers))
    mpz.mul_2exp!(area, level)
    _acc_cloud_P!(left, lower, axis)
    _acc_cloud_P!(right, upper, axis)
    mpz.add!(falling, left)
    mpz.sub!(falling, area)
    mpz.add!(rising, area)
    mpz.sub!(rising, right)
    mpz.sub!(left, right)
    mirrored ? mpz.sub!(moments.mass, left) : mpz.add!(moments.mass, left)
    return nothing
end

_acc_differences(values) = [map(-, values[j+1], values[j]) for j = 1:(length(values)-1)]

# Add the moments of a wide cloud that repeats with `period`. They are cubic polynomials in the
# number of the image as long as no knot of the cloud passes an edge of the cell. Between two such
# passages, four images give the sum over all of them.
function _acc_add_images!(moments, axis, center, level, edges, period, mirrored)
    half_width = axis.integers.half_width
    ends = map(edge -> axis.fine * edge - center, edges)
    from, to = fld(ends[1] - half_width, period) + 1, cld(ends[2] + half_width, period) - 1
    from <= to || return nothing
    cuts = BigInt[from, to+1]
    for place in ends, knot in (-half_width, zero(half_width), half_width)
        cut = fld(place + knot, period) + 1
        from < cut <= to && push!(cuts, cut)
    end
    sort!(unique!(cuts))
    for band = 1:(length(cuts)-1)
        images = cuts[band+1] - cuts[band]
        differences = map(0:Int(min(3, images - 1))) do j
            image = _CompositeCellMoments(false)
            place = center + (cuts[band] + j) * period
            _acc_add_image!(image, axis, place, level, edges, mirrored)
            (image.interior..., image.mass)
        end
        for order = 1:length(differences)
            count = binomial(images, order)
            for (total, value) in zip((moments.interior..., moments.mass), differences[1])
                Base.GMP.MPZ.add!(total, count * value)
            end
            differences = _acc_differences(differences)
        end
    end
    return nothing
end

# The number under which `place` holds the moments of a cell.
function _acc_cell!(axis::_CompositeCloudAxis, level::Int, first::Int)
    place = axis.place
    for k = 1:place.count
        place.keys[k] == (level, first) && return k
    end
    k = place.count += 1
    if k > length(place.keys)
        push!(place.keys, (level, first))
        push!(place.cells, _CompositeCellMoments(axis.side === :grounded))
    else
        place.keys[k] = (level, first)
    end
    _acc_cell_moments!(place.cells[k], axis, level, first)
    return k
end
function _acc_cell_moments!(moments::_CompositeCellMoments, axis::_CompositeCloudAxis, level, first)
    mpz = Base.GMP.MPZ
    place, edges = axis.place, (first, first + (1 << (axis.depth - level)))
    foreach(value -> mpz.set_si!(value, 0), moments.interior)
    mpz.set_si!(moments.mass, 0)
    if axis.narrow
        _acc_add_image!(moments, axis, place.center, level, edges, false)
        place.mirrored && _acc_add_image!(moments, axis, place.mirror, level, edges, true)
    elseif axis.side === :periodic
        _acc_add_images!(moments, axis, place.center, level, edges, axis.extent, false)
    else
        _acc_add_images!(moments, axis, place.center, level, edges, 2 * axis.extent, false)
        _acc_add_images!(moments, axis, -place.center, level, edges, 2 * axis.extent, true)
    end
    if axis.side === :grounded
        foreach(mpz.set!, moments.full, moments.interior)
        if place.cut
            # What lies behind a grounded wall acts on the wall.
            below, _, above = _acc_shares(axis)
            iszero(edges[1]) && mpz.add!(moments.full[1], below)
            edges[2] == axis.integers.cells << axis.depth && mpz.add!(moments.full[2], above)
        end
    end
    return nothing
end

# The parts of the cloud below, between and above grounded walls.
function _acc_shares(axis::_CompositeCloudAxis)
    unit = axis.integers.unit
    axis.side === :grounded || return zero(unit), unit, zero(unit)
    inside = _acc_cloud_P!(BigInt(), axis.place.center, axis)
    above = _acc_cloud_P!(BigInt(), axis.place.center - axis.extent, axis)
    return unit - inside, inside - above, above
end

# Place the cloud of a particle and find the leaves below it.
function _acc_cover!(clouds::_CompositeClouds{D}, mesh, position::NTuple{D,Any}) where {D}
    (; axes, bits, leaves, pending) = clouds
    foreach(_acc_place!, axes, position)
    empty!(leaves)
    empty!(pending)
    depth = axes[1].depth
    for root in CartesianIndices(map(_acc_roots, axes))
        push!(pending, (0, map(i -> i << depth, Tuple(root))))
    end
    while !isempty(pending)
        level, first = pop!(pending)
        shift = depth - level
        index = map(axes, first) do axis, i
            (mod(i, axis.integers.cells << depth) >> shift) + 1
        end
        leaf = get(mesh.leaf_index, (level, index), 0)
        if iszero(leaf)
            width = 1 << (shift - 1)
            for bit in bits
                child = map((i, b) -> i + b * width, first, bit)
                all(map((axis, i) -> _acc_touches(axis, i, width), axes, child)) &&
                    push!(pending, (level + 1, child))
            end
        else
            push!(leaves, (leaf, map((axis, i) -> _acc_cell!(axis, level, i), axes, first)))
        end
    end
    return nothing
end
@inline _acc_leaf_moments(clouds::_CompositeClouds, cells) =
    map((axis, k) -> axis.place.cells[k], clouds.axes, cells)

# The product of a charge and one moment of each axis.
@inline function _acc_product!(out::BigInt, charge::BigInt, moments::NTuple{D}, bit) where {D}
    mpz = Base.GMP.MPZ
    mpz.mul!(out, charge, moments[1][bit[1]+1])
    for d = 2:D
        mpz.mul!(out, moments[d][bit[d]+1])
    end
    return out
end

# Add the charge that the clouds of one population bring to each vertex, the part of it that lies
# behind grounded walls, and the charge in and behind each combination of walls.
@noinline function _acc_deposit!(
    vertices::Vector{BigInt},
    tails::Vector{BigInt},
    strata::Vector{BigInt},
    mesh::CartesianAMRHierarchy{D},
    ps,
    clouds::_CompositeClouds{D},
    least::Int,
) where {D}
    mpz = Base.GMP.MPZ
    charge, term, inner, mass = ntuple(_ -> BigInt(), Val(4))
    middle = (length(strata) + 1) ÷ 2
    for p in eachindex(ps.weight)
        q, weight, power = _yee_charge_power(ps, p)
        (iszero(q) || iszero(weight)) && continue
        _set_int64!(charge, q)
        _mul_int64!(charge, charge, weight)
        mpz.mul_2exp!(charge, power - least)
        _acc_cover!(clouds, mesh, ntuple(d -> ps.x[d][p], Val(D)))
        cut = any(axis -> axis.place.cut, clouds.axes)
        mpz.set_si!(mass, 0)
        for (leaf, cells) in clouds.leaves
            moments = _acc_leaf_moments(clouds, cells)
            full, interior = map(m -> m.full, moments), map(m -> m.interior, moments)
            for (vertex, bit) in zip(mesh.corners[leaf], clouds.bits)
                _acc_product!(term, charge, full, bit)
                mpz.add!(vertices[vertex], term)
                mpz.add!(mass, term)
                if cut
                    mpz.sub!(term, _acc_product!(inner, charge, interior, bit))
                    mpz.add!(tails[vertex], term)
                end
            end
        end
        mpz.mul!(term, charge, clouds.unit)
        mass == term || throw(ArgumentError("composite individual cloud lost physical mass"))
        if cut
            shares = map(_acc_shares, clouds.axes)
            for (k, side) in enumerate(_acc_strata(Val(D)))
                mpz.add!(strata[k], charge * prod(d -> shares[d][side[d]+2], 1:D))
            end
        else
            mpz.add!(strata[middle], term)
        end
    end
    return nothing
end

# The charges of the vertices as charges of the masters, times `scale`. A hanging vertex shares its
# charge among its masters.
function _acc_condense(mesh, vertices::Vector{BigInt}, scale::_CompositeQ)
    mpz = Base.GMP.MPZ
    common = foldl(
        (unit, pair) -> isone(pair.second) ? unit : lcm(unit, denominator(pair.second)),
        Iterators.flatten(mesh.rows);
        init = BigInt(1),
    )
    masters, term = [BigInt() for _ in mesh.masters], BigInt()
    for (row, charge) in zip(mesh.rows, vertices)
        iszero(charge) && continue
        for (master, share) in row
            mpz.mul!(term, charge, numerator(share) * div(common, denominator(share)))
            mpz.add!(masters[master], term)
        end
    end
    sum(masters; init = BigInt(0)) == common * sum(vertices; init = BigInt(0)) ||
        throw(ArgumentError("composite constraints lost charge"))
    factor = scale / common
    return [iszero(charge) ? zero(_CompositeQ) : charge * factor for charge in masters]
end

# The exact charge of all clouds at each master, its part between grounded walls and its rest, and
# the charge in each combination of walls. Without a grounded wall only the first one exists.
function _acc_particle_vectors(
    mesh::CartesianAMRHierarchy{D},
    species::AbstractVector,
    clouds::Tuple,
) where {D}
    grounded = !_camr_has_gauge(mesh)
    positions = ntuple(d -> [ps.x[d] for ps in species], Val(D))
    integers = _CompositeClouds(mesh, clouds, positions)
    least = _yee_least_charge_power(species)
    vertices, tails = [BigInt() for _ in mesh.vertices], [BigInt() for _ in mesh.vertices]
    strata = [BigInt() for _ = 1:3^D]
    for ps in species
        _acc_deposit!(vertices, tails, strata, mesh, ps, integers, least)
    end
    # Without any charge `least` has no meaning.
    scale = _exact_binary_scale(1 // integers.unit, least == typemax(Int) ? 0 : least)
    particle, none = _acc_condense(mesh, vertices, scale), _CompositeQ[]
    grounded || return (; particle, inside = none, tail = none, strata = none)
    total = sum(vertices; init = BigInt(0))
    total == sum(strata) || throw(ArgumentError("composite physical strata lost total charge"))
    total - sum(tails; init = BigInt(0)) == strata[(3^D+1)÷2] ||
        throw(ArgumentError("composite inside cloud charge differs from physical integral"))
    tail = _acc_condense(mesh, tails, scale)
    inside = map((charge, behind) -> iszero(behind) ? charge : charge - behind, particle, tail)
    return (; particle, inside, tail, strata = [charge * scale for charge in strata])
end

function _acc_background(mesh::CartesianAMRHierarchy{D}, background) where {D}
    depth = _camr_depth(mesh)
    # Each corner of a leaf takes an equal share of its volume, here in cells of the finest level.
    vertices = [BigInt() for _ in mesh.vertices]
    for ((level, _), corners) in zip(mesh.addresses, mesh.corners)
        volume = BigInt(1) << (D * (depth - level))
        foreach(vertex -> Base.GMP.MPZ.add!(vertices[vertex], volume), corners)
    end
    cells = prod(n -> BigInt(n) << depth, mesh.nbase)
    sum(vertices) == cells << D ||
        throw(ArgumentError("composite background volume normalization differs"))
    charge = _exact_rational(background) * prod(_exact_rational, mesh.L)
    return _acc_condense(mesh, vertices, charge / (cells << D))
end

function _acc_source(
    mesh::CartesianAMRHierarchy,
    species::AbstractVector,
    clouds::Tuple,
    background;
    periodic_neutrality::Symbol = :require,
    outward_flux::_CompositeQ = zero(_CompositeQ),
)
    charge = _acc_particle_vectors(mesh, species, clouds)
    _camr_has_gauge(mesh) && return _acc_gauged_source(
        mesh,
        species,
        charge.particle,
        background,
        periodic_neutrality,
        outward_flux,
    )
    bkg = _acc_background(mesh, background)
    all(i -> iszero(charge.tail[i]), mesh.free) ||
        throw(ArgumentError("composite wall tail reached an interior master"))
    total = charge.particle + bkg
    return _AdaptiveCompositeSource(total, charge.inside, charge.tail, bkg, charge.strata)
end

# The mean field of clouds in a potential that is given at all vertices. After `_acc_gather!` the
# field of one cloud is `field[d] * scale[d]`, exactly.
struct _CompositeGather{D,M}
    mesh::M
    clouds::_CompositeClouds{D}
    potential::Vector{BigInt}
    scale::NTuple{D,_PreparedFactor}
    field::NTuple{D,BigInt}
    scratch::NTuple{5,BigInt}
end
function _CompositeGather(mesh::M, raw, clouds, positions) where {D,M<:CartesianAMRHierarchy{D}}
    potential, common = _common_integers(raw)
    integers = _CompositeClouds(mesh, clouds, positions)
    scale = ntuple(Val(D)) do d
        _PreparedFactor(mesh.nbase[d] / (_exact_rational(mesh.L[d]) * integers.unit * common))
    end
    field, scratch = ntuple(_ -> BigInt(), Val(D)), ntuple(_ -> BigInt(), Val(5))
    return _CompositeGather{D,M}(mesh, integers, potential, scale, field, scratch)
end

function _acc_gather!(gather::_CompositeGather{D}, position::NTuple{D,Any}) where {D}
    mpz = Base.GMP.MPZ
    (; mesh, clouds, potential, field) = gather
    slope, term, mass, product, width = gather.scratch
    _acc_cover!(clouds, mesh, position)
    foreach(value -> mpz.set_si!(value, 0), field)
    mpz.set_si!(mass, 0)
    for (leaf, cells) in clouds.leaves
        moments = _acc_leaf_moments(clouds, cells)
        corners, level = mesh.corners[leaf], mesh.addresses[leaf][1]
        for d = 1:D
            # The potential falls along axis d between each corner and the next one.
            mpz.set_si!(slope, 0)
            for (k, bit) in enumerate(clouds.bits)
                iszero(bit[d]) || continue
                mpz.sub!(term, potential[corners[k]], potential[corners[k+(1<<(d-1))]])
                for j = 1:D
                    j == d || mpz.mul!(term, moments[j].full[bit[j]+1])
                end
                mpz.add!(slope, term)
            end
            mpz.mul!(slope, moments[d].mass)
            mpz.add!(field[d], mpz.mul_2exp!(slope, level))
        end
        mpz.add!(product, moments[1].full...)
        for d = 2:D
            mpz.mul!(product, mpz.add!(width, moments[d].full...))
        end
        mpz.add!(mass, product)
    end
    mass == clouds.unit || throw(ArgumentError("composite force cloud support lost unit mass"))
    return nothing
end
_acc_exact_field(gather::_CompositeGather{D}) where {D} =
    ntuple(c -> c <= D ? gather.field[c] * gather.scale[c].exact : zero(_CompositeQ), Val(3))
@inline function _acc_bounded_field(gather::_CompositeGather{D}) where {D}
    lead = gather.scratch[1]
    return ntuple(Val(3)) do c
        c <= D ? _bounded_product(gather.field[c], gather.scale[c], 0, lead) : _BOUNDED_ZERO
    end
end

function _acc_bins(species, mesh::CartesianAMRHierarchy{D}) where {D}
    count = length(mesh.addresses)
    counts = zeros(Int, count)
    locations = Vector{Vector{Int}}()
    total = 0
    for ps in species
        total = Base.checked_add(total, length(ps.weight))
        row = Int[]
        for p in eachindex(ps.weight)
            k = _camr_locate(mesh, ntuple(d -> ps.x[d][p], Val(D)))
            push!(row, k)
            counts[k] = Base.checked_add(counts[k], 1)
        end
        push!(locations, row)
    end
    offsets = Vector{Int}(undef, Base.checked_add(count, 1))
    offsets[1] = 1
    for k = 1:count
        offsets[k+1] = Base.checked_add(offsets[k], counts[k])
    end
    slots = copy(offsets[1:count])
    populations, particles = Vector{Int}(undef, total), Vector{Int}(undef, total)
    for (s, row) in enumerate(locations), (p, k) in enumerate(row)
        populations[slots[k]], particles[slots[k]] = s, p
        slots[k] += 1
    end
    return _CompositeParticleBins(offsets, populations, particles)
end
function _acc_validate_bins(bins, species, mesh)
    expected = _acc_bins(species, mesh)
    all(
        name -> isequal(getfield(bins, name), getfield(expected, name)),
        fieldnames(_CompositeParticleBins),
    ) || throw(ArgumentError("composite particle ownership bins changed"))
    return nothing
end
# A straight path between two points of one cell stays in it.
_acc_stays(mesh::CartesianAMRHierarchy{D}, old, new, p) where {D} =
    _camr_locate(mesh, ntuple(d -> old[d][p], Val(D))) ==
    _camr_locate(mesh, ntuple(d -> new[d][p], Val(D)))
function _acc_crossings(old, new, mesh::CartesianAMRHierarchy{D}) where {D}
    by_leaf = [Int[] for _ in mesh.addresses]
    for (i, face) in enumerate(mesh.faces)
        iszero(face.left) || push!(by_leaf[face.left], i)
        iszero(face.right) || push!(by_leaf[face.right], i)
    end
    events = _AdaptiveCompositeCrossing{D}[]
    for (s, (before, after)) in enumerate(zip(old, new)), p in eachindex(before.weight)
        _acc_stays(mesh, before.x, after.x, p) && continue
        x, y = ntuple(d -> _exact_rational(before.x[d][p]), D),
        ntuple(d -> _exact_rational(after.x[d][p]), D)
        x == y && continue
        hits = _acc_segment_hits(mesh, x, y, by_leaf)
        parameters = sort!(unique!(vcat(_CompositeQ[0, 1], collect(keys(hits)))))
        owner = _camr_locate(mesh, x)
        for i in eachindex(parameters)
            parameter = parameters[i]
            destination = if i == length(parameters)
                _camr_locate(mesh, y)
            else
                middle = (parameter + parameters[i+1]) / 2
                _camr_locate(mesh, ntuple(d -> x[d] + middle * (y[d] - x[d]), D))
            end
            if destination != owner
                axes = get(hits, parameter, ntuple(_ -> false, D))
                any(axes) ||
                    throw(ArgumentError("composite crossing changed owner without an interface"))
                push!(events, _AdaptiveCompositeCrossing(s, p, parameter, owner, destination, axes))
            end
            owner = destination
        end
    end
    return events
end

function _acc_segment_hits(mesh::CartesianAMRHierarchy{D}, x, y, by_leaf) where {D}
    faces = Set{Int}()
    for k in _camr_segment(mesh, x, y)
        union!(faces, by_leaf[k])
    end
    hits = Dict{_CompositeQ,NTuple{D,Bool}}()
    for i in sort!(collect(faces))
        face = mesh.faces[i]
        face.left > 0 && face.right > 0 || continue
        d, delta = face.axis, y[face.axis] - x[face.axis]
        iszero(delta) && continue
        parameter = (face.lower[d] - x[d]) / delta
        0 <= parameter <= 1 || continue
        point = ntuple(j -> x[j] + parameter * (y[j] - x[j]), D)
        all(j -> face.lower[j] <= point[j] <= face.upper[j], 1:D) || continue
        previous = get(hits, parameter, ntuple(_ -> false, D))
        hits[parameter] = ntuple(j -> previous[j] || j == d, D)
    end
    return hits
end
