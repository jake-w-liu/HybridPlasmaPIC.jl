# Triangular clouds on refined rectangles and boxes with grounded, insulated or periodic sides.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
const Q = H._exact_rational
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

# Two cells of width 3/2 per axis. The one at the upper corner is split.
function box(sides...)
    corner = map(_ -> 2, sides)
    periodic, neumann = sides .== :periodic, sides .== :insulated
    return CartesianAMRHierarchy(corner, map(_ -> 3.0, sides), ((0, corner),); periodic, neumann)
end

function population(points, ::Type{T} = Float64; q = 1, weight = 1) where {T}
    p = ParticleSet{length(first(points)),T}(length(points); q)
    for (d, x) in enumerate(p.x)
        x .= getindex.(points, d)
    end
    p.weight .= weight
    return p
end

# Where a point of the cloud acts: on a grounded wall if it lies behind it, at its mirror image
# behind an insulated wall, or whole periods away. Also whether it lies between grounded walls
# and in which direction the image moves.
function image(side, y, L)
    side === :grounded && return clamp(y, 0, L), 0 < y < L, 0 < y < L
    side === :periodic && return mod(y, L), 1, 1
    z = mod(y, 2L)
    return z < L ? (z, 1, 1) : (2L - z, 1, -1)
end

# Means over the cloud of the two linear functions of the cell [lo, hi], of the same functions
# without the points behind a wall, and of the direction of motion. The integrand is quadratic
# between its kinks, so Milne's rule is exact.
function axis_means(side, x, a, lo, hi, L)
    reach = ceil(Int, a / L) + 1
    kinks = [s * e + n * L for e in (lo, hi) for s in (-1, 1) for n = -reach:reach]
    ends = sort!(unique!([x - a; x; x + a; filter(y -> abs(y - x) < a, kinks)]))
    total = zeros(Rational{BigInt}, 5)
    for (l, u) in zip(ends, ends[2:end])
        for (y, factor) in (((3l + u) / 4, 2), ((l + u) / 2, -1), ((l + 3u) / 4, 2))
            z, inside, direction = image(side, y, L)
            lo <= z <= hi || continue
            right = (z - lo) / (hi - lo)
            values = (1 - right, right, inside * (1 - right), inside * right, direction)
            total .+= (factor * (u - l) / 3 * (a - abs(y - x)) / a^2) .* values
        end
    end
    return total
end

# For each vertex, the mean over the cloud of its function, of the part between grounded walls,
# and of the derivatives with respect to the position of the cloud.
function cloud_means(mesh, sides, x, widths)
    D, vertices = length(sides), Dict(v => i for (i, v) in enumerate(mesh.vertices))
    full, inside, slopes... = [zeros(Rational{BigInt}, length(vertices)) for _ = 1:D+2]
    for (lower, upper) in zip(mesh.lower, mesh.upper)
        m = [axis_means(sides[d], x[d], widths[d], lower[d], upper[d], 3) for d = 1:D]
        for corner in Iterators.product(map(_ -> 1:2, sides)...)
            v = vertices[ntuple(d -> (lower, upper)[corner[d]][d], D)]
            full[v] += prod(d -> m[d][corner[d]], 1:D)
            inside[v] += prod(d -> m[d][corner[d]+2], 1:D)
            for d = 1:D
                slope = (-1)^corner[d] * m[d][5] / (upper[d] - lower[d])
                slopes[d][v] += slope * prod(j -> j == d ? 1 : m[j][corner[j]], 1:D)
            end
        end
    end
    return full, inside, slopes
end

# Parts of the cloud below, between and above two grounded walls.
function shares(side, x, a)
    side === :grounded || return 0, 1, 0
    below, above = max(a - x, 0)^2 / 2a^2, max(a - 3 + x, 0)^2 / 2a^2
    return below, 1 - below - above, above
end

@testset "Charge and force are means over the cloud: $(join(sides, ", ")) sides" for sides in (
    (:grounded, :grounded),
    (:periodic, :periodic),
    (:grounded, :periodic, :insulated),
)
    mesh, D = box(sides...), length(sides)
    # The clouds lie near the lower walls, near the upper ones and over the split cell.
    points = [(0.25, 0.5, 1.75)[1:D], (2.7, 2.9, 0.1)[1:D], (1.6, 1.5, 2.25)[1:D]]
    species = [
        population(points[1:1], Float32; q = 3, weight = 0.5),
        population(points[2:3]; q = -0.3, weight = [2.3, 0.7]),
    ]
    raw = [Q((-1)^i * i) / 3 for i in eachindex(mesh.vertices)]
    condense(charge) = [
        sum(q * w for (q, row) in zip(charge, mesh.rows) for (j, w) in row if j == i) for
        i in eachindex(mesh.masters)
    ]
    # The widest cloud covers seven periods.
    for halves in ((0.3, 0.6f0, 2.0), (2.0, 21.5, 7.5))
        clouds = YeeTriangularCloud.(halves[1:D])
        widths = Q.(halves[1:D])
        full, inside, strata = 0, 0, 0
        for p in species, i in eachindex(p.weight)
            x, charge = ntuple(d -> Q(p.x[d][i]), D), Q(p.q) * Q(p.weight[i])
            means = cloud_means(mesh, sides, x, widths)
            full, inside = full .+ charge * means[1], inside .+ charge * means[2]
            strata = strata .+ charge * prod.(Iterators.product(shares.(sides, x, widths)...))
            force = ntuple(d -> d <= D ? -sum(raw .* means[3][d]) : 0, 3)
            gather = H._CompositeGather(mesh, raw, clouds, map(v -> [[v]], x))
            H._acc_gather!(gather, x)
            @test H._acc_exact_field(gather) == force
            rounded = map(E -> H._bounded_round(Float64, E), H._acc_bounded_field(gather))
            @test rounded == map(E -> (Float64(E), true), force)
        end
        result = H._acc_particle_vectors(mesh, species, clouds)
        @test result.particle == condense(full)
        if :grounded in sides
            @test result.inside == condense(inside) && result.strata == vec(strata)
        end
    end
end

@testset "A uniform background balances the charge or the flux of a box without ground" begin
    ion, narrow = population([(0.7, 2.9)]), YeeTriangularCloud.((0.5, 0.5))
    torus, insulated = box(:periodic, :periodic), box(:insulated, :insulated)
    # The images of a cloud whose half width is a whole period add up to a uniform charge.
    clouds = YeeTriangularCloud.((3.0, 6.0))
    source = H._acc_source(torus, [ion], clouds, 1 / 4; periodic_neutrality = :neutralize)
    @test all(iszero, source.total) && source.background == -source.particle
    @test source.background_density == -1 // 9 && source.declared_background == 9 // 4
    @test source.neutralizing_charge == -1 - 9 // 4
    flux = Q(1 + 9 / 4)
    source = H._acc_source(insulated, [ion], narrow, 1 / 4; outward_flux = flux)
    @test sum(source.total) == flux && source.background_density == 1 // 4
    refuse(policy) = () -> H._acc_source(insulated, [ion], narrow, 0; periodic_neutrality = policy)
    check_inputs(
        "must equal the prescribed outward flux" => refuse(:require),
        "must be :require or :neutralize" => refuse(:drop),
    )
end

event(e) = (e.particle, e.parameter, e.from, e.to, e.axes)

# Cells 1, 2 and 3 are at the origin, above it and to the right of it. The split cell holds 4 to
# 7 in the same order. A side belongs to the cell above or to the right of it.
@testset "A straight path lists the cells that it enters" begin
    mesh, x = box(:grounded, :grounded), (true, false)
    # Two paths cross the split cell, along its diagonal and beside it. One ends on a side, one
    # leaves a side backwards, one moves along a side and one does not move.
    start = [(0.75, 0.75), (0.75, 1.875), (0.75, 0.75), (1.5, 0.75), (1.5, 0.75), (1.0, 1.0)]
    stop = [(2.625, 2.625), (2.625, 1.875), (1.5, 0.75), (0.75, 0.75), (1.5, 1.875), (1.0, 1.0)]
    expected = [
        (1, 2 // 5, 1, 4, (true, true)),
        (1, 4 // 5, 4, 7, (true, true)),
        (2, 2 // 5, 2, 4, x),
        (2, 4 // 5, 4, 6, x),
        (3, 1, 1, 3, x),
        (4, 0, 3, 1, x),
        (5, 2 // 3, 3, 4, (false, true)),
    ]
    old, new = population(start), population(stop)
    @test event.(H._acc_crossings([old], [new], mesh)) == expected
    bins = H._acc_bins([old, new], mesh)
    @test bins.offsets == [1, 6, 7, 10, 11, 11, 12, 13]
    @test bins.particle[1:7] == [1, 3, 6, 4, 6, 2, 4] && bins.species[1:7] == [1, 1, 1, 2, 2, 1, 1]
    @test H._acc_validate_bins(bins, [old, new], mesh) === nothing
    bins.particle[1] = 2
    @test_throws "ownership bins changed" H._acc_validate_bins(bins, [old, new], mesh)
end

@testset "A path on a torus keeps its periods and their order" begin
    mesh, x = box(:periodic, :periodic), (true, false)
    # Two periods to the right, half a period to the left, and the same through a corner.
    old = population(fill((0.75, 0.75), 3))
    new = population([(0.75, 0.75), (2.25, 0.75), (2.25, 2.25)])
    winding = [(BigInt[2, -1, -1], BigInt[0, 0, -1])]
    events, before, after = H._pacc_crossings(mesh, [old.x], [new], winding)
    expected = [
        (1, 1 // 8, 1, 3, x),
        (1, 3 // 8, 3, 1, x),
        (1, 5 // 8, 1, 3, x),
        (1, 7 // 8, 3, 1, x),
        (2, 1 // 2, 1, 3, x),
        (3, 1 // 2, 1, 7, (true, true)),
    ]
    @test event.(events) == expected
    @test before == [(0, 0), (0, 0), (1, 0), (1, 0), (0, 0), (0, 0)]
    @test after == [(0, 0), (1, 0), (1, 0), (2, 0), (-1, 0), (-1, -1)]
    # A path through 2^70 periods has too many entries for a list.
    winding[1][1][1] = big(2)^70
    @test_throws "seam count does not fit Int" H._pacc_crossings(mesh, [old.x], [new], winding)
end

@testset "A drift keeps the period count and the rounding of its end" begin
    drift(x, displacement, periodic) = H._pacc_transport_axis(x, displacement, 1.0, 3.0, periodic)
    @test drift(0.5, -8.0, true) == (wrapped = 1.5, lifted = -7.5, winding = -3, defect = 0)
    defect = Q(0.6) - Q(0.5) - Q(0.1)
    @test drift(0.5, 0.1, false) == (wrapped = 0.6, lifted = Q(0.6), winding = 0, defect = defect)
    # An end that is less than half a unit below 3 rounds to 3, which is 0 of the next period.
    last = prevfloat(3.0)
    gap = 3 - last
    @test drift(last, 3gap / 4, true) == (wrapped = 0, lifted = 3, winding = 1, defect = gap / 4)
    check_inputs(
        "stored drift touches or crosses" => () -> drift(last, 3gap / 4, false),
        "ideal drift touches or crosses" => () -> drift(0.5, -0.5, false),
    )
end
