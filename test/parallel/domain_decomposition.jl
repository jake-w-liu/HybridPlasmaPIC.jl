using HybridPlasmaPIC, Test, Main.TestSupport

@testset "Ranks are numbered along the first axis and periodic axes wrap" begin
    layout = LogicalRankLayout(Int8.((3, 2)); periodic = (true, false))
    @test nranks(layout) == 6
    @test [rank_coords(layout, r) for r = 1:6] == [(1, 1), (2, 1), (3, 1), (1, 2), (2, 2), (3, 2)]
    @test all(rank_index(layout, rank_coords(layout, r)) == r for r = 1:6)
    @test rank_index(layout, (4, 1)) == 1
    @test rank_index(layout, (0, 2)) == 6
    @test rank_index(layout, (typemin(Int), 1)) == mod1(big(typemin(Int)), 3)
    @test rank_index(layout, (1, 0)) === rank_index(layout, (1, 3)) === nothing
end

@testset "A position belongs to the rank whose bounds contain it" begin
    # Up to four ranks are searched. Longer axes start from an estimate, which rounding can
    # move across a cut. The product of the largest length and the rank count overflows.
    for T in (Float32, Float64), count in (3, 7), L in (T(0.3), floatmax(T))
        g = FourierGrid((8,), (L,))
        layout = LogicalRankLayout((count,); periodic = (false,))
        bounds = [rank_bounds(g, layout, r) for r = 1:count]
        @test bounds[1].lo == (0,) && bounds[count].hi == (L,)
        @test all(bounds[r].hi == bounds[r+1].lo for r = 1:(count-1))
        # Each cut is a product and a quotient, so it carries two roundings.
        cuts = [only(b.hi) for b in bounds]
        exact = [Rational{BigInt}(L) * r / count for r = 1:count]
        @test all(abs.(cuts .- exact) .<= 2 .* eps.(cuts))
        owner(x) = rank_of_position((x,), g, layout)
        @test [owner(only(b.lo)) for b in bounds] == 1:count
        @test [owner(prevfloat(cut)) for cut in cuts] == 1:count
        @test owner(L) === owner(-nextfloat(zero(T))) === nothing
    end

    # A periodic axis wraps first. The image of -eps / 4 rounds to 1, which is the same point
    # as 0. The second axis has no image.
    g = FourierGrid((4, 4), (1.0, 2.0))
    layout = LogicalRankLayout((4, 2); periodic = (true, false))
    @test rank_of_position((-0.25, 0.5), g, layout) == 4
    @test rank_of_position((2.3, 1.5), g, layout) == 6
    @test rank_of_position((-eps() / 4, 0.5), g, layout) == 1
    @test rank_of_position((0.5, 2.0), g, layout) === nothing
end

@testset "Halos copy the neighboring interior cells" begin
    # Interior cell i of rank r holds 10r + i, and the slabs have one to three interior cells.
    slabs() = [[0; 10r .+ (1:r); 0] for r = 1:3]
    ring = LogicalRankLayout((3,))
    line = LogicalRankLayout((3,); periodic = (false,))
    ranks = slabs()
    @test exchange_field_halos!(ranks, ring) == (exchanged = 6, filled = 0)
    @test ranks == [[33, 11, 21], [11, 21, 22, 31], [22, 31, 32, 33, 11]]
    ranks = slabs()
    @test exchange_field_halos!(ranks, line; fill_value = 7) == (exchanged = 4, filled = 2)
    @test ranks == [[7, 11, 21], [11, 21, 22, 31], [22, 31, 32, 33, 7]]

    # Two components on a 3 by 5 grid whose second axis is split into 2 and 3 cells. With
    # ghosts, each slab must show the global field at the wrapped indices.
    globally(c, i, j) = 100c + 10i + mod1(j, 5)
    owned = (1:2, 3:5)
    slab(c, js) = [j in js ? globally(c, i, j) : 0 for i = 1:3, j = (first(js)-2):(last(js)+2)]
    with_ghosts(c, js) = [globally(c, i, j) for i = 1:3, j = (first(js)-2):(last(js)+2)]
    fields = [(slab(1, js), slab(2, js)) for js in owned]
    layout = LogicalRankLayout((1, 2))
    # Two ranks times two faces of 3 by 2 cells times two components.
    @test exchange_field_halos!(fields, layout; halo = 2) == (exchanged = 48, filled = 0)
    @test fields == [(with_ghosts(1, js), with_ghosts(2, js)) for js in owned]

    # One rank has no neighbor, so nothing is exchanged.
    @test exchange_field_halos!([[1, 2, 3]], LogicalRankLayout((1,))) == (exchanged = 0, filled = 0)
end

@testset "Ghost moments are added to the cells that they stand for" begin
    slabs() = [[1, 10, 2], [3, 20, 30, 4], [5, 40, 6]]
    ring = LogicalRankLayout((3,))
    line = LogicalRankLayout((3,); periodic = (false,))
    ranks = slabs()
    @test exchange_ghost_moments!(ranks, ring) == (exchanged = 6, dropped = 0)
    @test ranks == [[0, 10 + 3 + 6, 0], [0, 20 + 2, 30 + 5, 0], [0, 40 + 4 + 1, 0]]
    ranks = slabs()
    @test exchange_ghost_moments!(ranks, line; clear_ghosts = false) == (exchanged = 4, dropped = 2)
    @test ranks == [[1, 10 + 3, 2], [3, 20 + 2, 30 + 5, 4], [5, 40 + 4, 6]]
    moments = [(slab, -slab) for slab in slabs()]
    @test exchange_ghost_moments!(moments, line) == (exchanged = 8, dropped = 4)
    @test moments == [(slab, -slab) for slab in ([0, 13, 0], [0, 22, 35, 0], [0, 44, 0])]
end

@testset "Diagnostics combine leaf by leaf and count true flags" begin
    parts = [(n = r, flags = [true, r > 1], pair = (r / 2, [r; -r;;])) for r = 1:3]
    @test sum_diagnostics(parts) == (n = 6, flags = [3, 2], pair = (3.0, [6; -6;;]))
    @test min_diagnostics(parts) == (n = 1, flags = [true, false], pair = (0.5, [1; -3;;]))
    @test max_diagnostics(parts) == (n = 3, flags = [true, true], pair = (1.5, [3; -1;;]))
    @test parts[1].pair[2] == [1; -1;;]
    @test reduce_diagnostics([true]) === 1
end

@testset "Invalid layouts, slabs and diagnostics are rejected" begin
    g = FourierGrid((8,), (1.0,))
    two, square = LogicalRankLayout((2,)), LogicalRankLayout((2, 2))
    slab = zeros(4)
    halos(ranks, layout = two; halo = 1) = exchange_field_halos!(ranks, layout; halo)
    check_inputs(
        "layout dimension must be >= 1" => () -> LogicalRankLayout(()),
        "ranks[1] must be a positive integer" => () -> LogicalRankLayout((0,)),
        "rank counts must be positive" => () -> LogicalRankLayout((0,), (true,)),
        "total rank count must fit in Int" => () -> LogicalRankLayout((typemax(Int), 2)),
        "periodic length must equal" => () -> LogicalRankLayout((2,); periodic = (true, true)),
        "rank must be in 1:2" => () -> rank_coords(two, 3),
        "coords[1] must fit in Int" => () -> rank_index(two, (big(2)^63,)),
        "x[1] must be finite" => () -> rank_of_position((NaN,), g, two),
        "supports one decomposed axis" => () -> halos([zeros(4, 4) for _ = 1:4], square),
        "halo must be a positive integer" => () -> halos([zeros(4), zeros(4)]; halo = 0),
        "number of slabs must equal nranks" => () -> halos([slab]),
        "components must have disjoint storage" => () -> halos([(slab, slab), (slab, slab)]),
        "slabs on ranks 1 and 2 must have disjoint storage" => () -> halos([slab, slab]),
        "rank 2 component 1 is too short for halo=2" => () -> halos([zeros(6), slab]; halo = 2),
        "different face shape" =>
            () -> halos([zeros(4, 2), zeros(4, 3)], LogicalRankLayout((2, 1))),
        "different face shape" =>
            () -> halos([zeros(2, 4), zeros(3, 4)], LogicalRankLayout((1, 2))),
        "op must be :sum, :min, or :max" => () -> reduce_diagnostics([1]; op = :mean),
        "empty diagnostic collection" => () -> reduce_diagnostics(Int[]),
        "must have the same keys" => () -> reduce_diagnostics([(a = 1,), (b = 1,)]),
        "must have the same length" => () -> reduce_diagnostics([(1,), (1, 2)]),
        "leaves must be arrays" => () -> reduce_diagnostics([[1], 1]),
        "do not match" => () -> reduce_diagnostics([[1], [1, 2]]),
        "leaves must be numbers" => () -> reduce_diagnostics([1, "1"]),
        "unsupported diagnostic reduction leaf" => () -> reduce_diagnostics(["1"]),
    )
end
