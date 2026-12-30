# Dyadic refinement in two and three dimensions: geometry, constraints and searches.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
const Q = H._exact_rational
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

# Nine unit cells. One of them is split into four.
square(refinements; options...) = CartesianAMRHierarchy((3, 3), (3.0, 3.0), refinements; options...)

@testset "Hanging vertices interpolate every multilinear function" begin
    # The middle one of 3^D cells splits into 2^D. Its 3^D vertices replace 2^D old ones, and
    # all new ones except the center lie on a side of a coarse neighbor.
    for (D, T) in ((2, Float64), (3, Float32))
        lengths = ntuple(d -> T(d + 2), D)
        mesh = CartesianAMRHierarchy(ntuple(_ -> 3, D), lengths, ((0, ntuple(_ -> 2, D)),))
        hanging = 3^D - 2^D - 1
        @test length(mesh.addresses) == 3^D + 2^D - 1 && sum(mesh.volumes) == prod(lengths)
        @test length(mesh.vertices) == 4^D + 1 + hanging && length(mesh.masters) == 4^D + 1
        @test length(mesh.free) == 2^D + 1
        masters = mesh.vertices[mesh.masters]
        f(x) = prod(d -> 1 + d * x[d], 1:D)
        for (x, row) in zip(mesh.vertices, mesh.rows)
            @test sum(w * f(masters[i]) for (i, w) in row) == f(x)
            @test all(w -> w == 1 // length(row), last.(row))
        end
    end
end

@testset "Corner and hanging traces agree with exact interpolation" begin
    for D in (2, 3), periodic in (true, false)
        n = ntuple(_ -> 3, D)
        L = ntuple(d -> (5.0 + d) / 7, D)
        mesh = CartesianAMRHierarchy(n, L, ((0, n),); periodic)
        # The first and last leaves cover a coarse cell and a child.
        for k in (1, length(mesh.corners))
            lower, upper = mesh.lower[k], mesh.upper[k]
            args = (mesh.corners[k], mesh.rows, lower, upper)
            for offset in Iterators.product(ntuple(_ -> 0:2, D)...)
                point = ntuple(d -> lower[d] + offset[d] * (upper[d] - lower[d]) / 2, D)
                @test H._camr_trace(args..., point) == H._camr_row(args..., point)
            end
        end
    end
end

@testset "Leaf order agrees with exact lower bounds on every level" begin
    for (D, T) in ((2, Float64), (3, Float32))
        n = ntuple(d -> d + 2, D)
        L = ntuple(d -> T(d / 7), D)
        first_cell = ntuple(_ -> 1, D)
        mesh = CartesianAMRHierarchy(n, L, ((0, first_cell), (1, first_cell)))
        @test issorted(mesh.lower)
        @test all(eachindex(mesh.addresses)) do k
            level, index = mesh.addresses[k]
            mesh.lower[k] == ntuple(d -> Q(L[d]) * (index[d] - 1) / (n[d] << level), D)
        end
    end
end

@testset "Constraints cross a seam of a torus" begin
    # Places are relative to the upper corner of the refined cell and wrap at 3, so that its
    # center is at 5/2 and its sides are at 0 and 2. Each vertex maps to its masters.
    expected = Dict{Any,Any}((i, j) => Dict((i, j) => 1) for i = 0:2 for j = 0:2)
    expected[(5 // 2, 5 // 2)] = Dict((5 // 2, 5 // 2) => 1)
    for s in (0, 2)
        expected[(5 // 2, s)] = Dict((0, s) => 1 // 2, (2, s) => 1 // 2)
        expected[(s, 5 // 2)] = Dict((s, 0) => 1 // 2, (s, 2) => 1 // 2)
    end
    for cell in ((2, 2), (1, 1), (3, 2), (1, 3))
        mesh = square(((0, cell),); periodic = true)
        place(x) = mod.(x .- cell, 3)
        masters = place.(mesh.vertices[mesh.masters])
        @test Set(place.(mesh.vertices)) == keys(expected)
        for (x, row) in zip(mesh.vertices, mesh.rows)
            @test Dict(masters[i] => w for (i, w) in row) == expected[place(x)]
        end
    end
end

@testset "Grounded, insulated and periodic axes close every cell" begin
    # The refined cell touches the upper x side, where a periodic mesh has one more hanging
    # vertex. A grounded mesh has 18 masters, 13 of them on the box.
    for (periodic, neumann, masters, boundary) in (
        ((false, false), (false, false), 18, 13),
        ((false, false), (true, true), 18, 0),
        ((true, false), (false, false), 13, 6),
        ((true, false), (false, true), 13, 0),
        ((true, true), (false, false), 10, 0),
    )
        mesh = square(((0, (3, 2)),); periodic, neumann)
        @test (length(mesh.masters), length(mesh.boundary)) == (masters, boundary)
        # Without a grounded side, the master at the origin fixes the constant.
        @test mesh.gauge == (boundary == 0) && mesh.periodic == all(periodic)
        fixed = boundary == 0 ? [1] : mesh.boundary
        @test mesh.free == setdiff(1:masters, fixed) && all(iszero, mesh.free_index[fixed])
        @test mesh.free_index[mesh.free] == 1:length(mesh.free)
        # The faces on each side of a cell add up to its cross-section. So do the seams.
        for (k, (lower, upper)) in enumerate(zip(mesh.lower, mesh.upper)), d = 1:2
            area(parts, side) = sum(
                part -> part.axis == d && getfield(part, side) == k ? part.area : 0 // 1,
                parts;
                init = 0 // 1,
            )
            section = upper[3-d] - lower[3-d]
            @test area(mesh.faces, :left) == area(mesh.faces, :right) == section
            @test area(mesh.seams, :left) == (periodic[d] && upper[d] == 3 ? section : 0)
            @test area(mesh.seams, :right) == (periodic[d] && lower[d] == 0 ? section : 0)
        end
        for part in [mesh.faces; mesh.seams]
            d = part.axis
            @test part.lower[d] == part.upper[d] && part.area == part.upper[3-d] - part.lower[3-d]
        end
    end
end

@testset "Searches in the tree find the same leaves as a search over all" begin
    rng = Xoshiro(0xa4)
    # Steps of 1/8 meet sides and corners of the cells of width 1, 1/2 and 1/4.
    point() = ntuple(_ -> big(rand(rng, 1:23)) // 8, 2)
    mesh = square(((0, (1, 1)), (1, (1, 1))))
    leaves = eachindex(mesh.addresses)
    inside(x, k) = all(mesh.lower[k] .<= x .< mesh.upper[k])
    # A box and a segment are apart exactly if an axis or the normal of the segment
    # separates them.
    function meets(x, y, k)
        lower, upper = mesh.lower[k], mesh.upper[k]
        all(min.(x, y) .<= upper) && all(max.(x, y) .>= lower) || return false
        side(a, b) = (y[1] - x[1]) * (b - x[2]) - (y[2] - x[2]) * (a - x[1])
        sides = [side(a, b) for a in (lower[1], upper[1]) for b in (lower[2], upper[2])]
        return minimum(sides) <= 0 <= maximum(sides)
    end
    for trial = 1:40
        x = point()
        y = trial == 1 ? x : point()
        @test H._camr_locate(mesh, x) == only(filter(k -> inside(x, k), leaves))
        # Stored numbers next to a side of a cell and on it.
        for shift in (-1, 0, 1)
            near = map(v -> nextfloat(Float64(v), shift), x)
            @test H._camr_locate(mesh, near) == only(filter(k -> inside(Q.(near), k), leaves))
        end
        @test H._camr_segment(mesh, x, y) == filter(k -> meets(x, y, k), leaves)
        lo, hi = min.(x, y), max.(x, y) .+ 1 // 8
        touching = filter(k -> all(lo .<= mesh.upper[k]) && all(hi .>= mesh.lower[k]), leaves)
        overlapping = filter(k -> all(lo .< mesh.upper[k]) && all(hi .> mesh.lower[k]), leaves)
        @test H._camr_query(mesh, lo, hi; closed = true) == touching
        @test H._camr_query(mesh, lo, hi) == overlapping
    end
    corner = (Q(3), Q(3))
    for x in (corner, Float64.(corner))
        @test H._camr_locate(mesh, x; trace = true) == last(leaves)
    end
    @test isempty(H._camr_query(mesh, corner .+ 1, corner .+ 2; closed = true))
    # On a torus, the neighbors of a cell also touch one of its images.
    torus = square(((0, (1, 1)),); periodic = true)
    for (lo, hi) in zip(torus.lower, torus.upper)
        neighbors = filter(eachindex(torus.addresses)) do k
            all(1:2) do d
                any(s -> lo[d] + s <= torus.upper[k][d] && hi[d] + s >= torus.lower[k][d], -3:3:3)
            end
        end
        @test H._camr_neighbors(torus, lo, hi) == neighbors
    end
end

@testset "Ghost cells take exact shares of the leaves below them" begin
    mesh = CartesianAMRHierarchy((4, 4), (4.0, 4.0), ((0, (1, 2)),); periodic = (true, false))
    for (patch, layers, block, spacing) in ((1, 1, (1:4, 1:4), 1 // 1), (2, 2, (1:2, 3:4), 1 // 2))
        shell = cartesian_amr_patch_ghosts(mesh, patch; layers)
        ranges = map(r -> (first(r)-layers):(last(r)+layers), block)
        inside(i, j) = i in block[1] && j in block[2]
        expected = [(i, j) for j in ranges[2] for i in ranges[1] if !inside(i, j)]
        @test [cell.index for cell in shell] == expected
        for cell in shell
            @test cell.lower == spacing .* (cell.index .- 1) && cell.upper == spacing .* cell.index
            side = cell.upper[2] <= 0 ? -1 : cell.lower[2] >= 4 ? 1 : 0
            turns = fld(cell.lower[1], 4)
            @test cell.exterior == (0, side) && cell.periodic_shift == (turns, 0)
            shares = map(mesh.lower, mesh.upper) do lower, upper
                prod(1:2) do d
                    shift = d == 1 ? 4 * turns : 0
                    top = min(upper[d], cell.upper[d] - shift)
                    max(top - max(lower[d], cell.lower[d] - shift), 0) / spacing
                end
            end
            expected = side == 0 ? Dict(k => s for (k, s) in enumerate(shares) if s > 0) : Dict()
            @test Dict(cell.sources) == expected
        end
    end
    @test isempty(cartesian_amr_patch_ghosts(mesh, 1; layers = 0))
end

@testset "Invalid refinements and changed meshes are refused" begin
    # The order of the refinements does not matter.
    mesh = square([(1, (1, 1)), (0, (1, 1))])
    @test mesh.refinements == ((0, (1, 1)), (1, (1, 1))) && H._camr_validate(mesh) === nothing
    changed = square(((0, (2, 2)),))
    changed.free[1] += 1
    check_inputs(
        "requires D=2 or D=3" => () -> CartesianAMRHierarchy((3,), (3.0,)),
        "base counts must be >=2" => () -> CartesianAMRHierarchy((1, 3), (3.0, 3.0)),
        "lengths must be finite positive" => () -> CartesianAMRHierarchy((3, 3), (3.0, 0.0)),
        "must be disjoint" => () -> square((); periodic = true, neumann = (true, false)),
        "require a tuple or vector" => () -> square(1),
        "(level, D-tuple" => () -> square(((0, (1,)),)),
        "indices must fit Int" => () -> square(((0, (0, 1)),)),
        "duplicate" => () -> square(((0, (1, 1)), (0, (1, 1)))),
        "outside its level" => () -> square(((0, (4, 1)),)),
        "missing an ancestor" => () -> square(((1, (1, 1)),)),
        # A cell of width 1/4 may touch the box, but not a cell of width 1, also across a seam.
        "face/edge/corner neighbors violate" => () -> square(((0, (1, 1)), (1, (2, 2)))),
        "periodic face/edge/corner" =>
            () -> square(((0, (1, 1)), (1, (1, 1))); periodic = (true, false)),
        "outside its admitted physical box" => () -> H._camr_locate(mesh, (Q(1), Q(3))),
        "constraint cache changed" => () -> cartesian_amr_patch_ghosts(changed, 1),
        "ghost patch index" => () -> cartesian_amr_patch_ghosts(mesh, 4),
        "ghost layers" => () -> cartesian_amr_patch_ghosts(mesh, 1; layers = -1),
    )
end
