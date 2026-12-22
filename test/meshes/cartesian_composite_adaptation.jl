# Which cells of a Cartesian hierarchy a refinement adds around the marked ones.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const MESH = CartesianAMRHierarchy((4, 4), (4.0, 4.0); periodic = (true, false))
const COUNTS = H._aca_denominators((4, 4), 2)
cells(level, columns, rows) = Set((level, (i, j)) for i in columns for j in rows)
function buffered(tags, margin; options...)
    refined = Set{Tuple{Int,NTuple{2,Int}}}()
    H._aca_buffer_tags!(refined, MESH, tags, COUNTS, margin; options...)
    return refined
end

@testset "A buffer goes around a period and ends at a wall" begin
    @test COUNTS == [(4, 4), (8, 8), (16, 16)]
    @test buffered([(0, (1, 2))], 0) == cells(0, 1, 2)
    @test buffered([(0, (1, 2))], 1) == cells(0, (4, 1, 2), 1:3)
    @test buffered([(0, (1, 1))], 1) == cells(0, (4, 1, 2), 1:2)
    @test buffered([(0, (1, 2))], 2) == cells(0, 1:4, 1:4)
    # Cells of level 1 bring the cells of level 0 around them.
    @test buffered([(1, (8, 3))], 1) == cells(1, (7, 8, 1), 2:4) ∪ cells(0, (4, 1), 1:2)
    last = typemax(Int)
    @test H._aca_periodic_buffer(last, last, 1) == [1, last - 1, last]
end

@testset "Cells beside much smaller ones are split until the levels differ by one" begin
    # The cells of width 1/4 at the origin touch one cell of width 1, across the seam.
    function balanced(limit; options...)
        refined = Set([(0, (1, 1)), (1, (1, 1))])
        return H._aca_balance!(refined, MESH, COUNTS, limit; options...), refined
    end
    added, refined = balanced(2)
    @test (added, refined) == (1, Set([(0, (1, 1)), (1, (1, 1)), (0, (4, 1))]))
    leaves = H._aca_leaves((4, 4), refined)
    @test length(leaves) == 16 + 3 * 3 && allunique(leaves)
    mesh = CartesianAMRHierarchy((4, 4), (4.0, 4.0), collect(refined); periodic = (true, false))
    @test Set(leaves) == Set(mesh.addresses)
    check_inputs(
        "exceeds requested maximum level" => () -> balanced(0),
        "proposal exceeds its leaf budget" => () -> balanced(2; cap = 2),
        "buffer alone exceeds its leaf budget" => () -> buffered([(0, (1, 2))], 1; cap = 8),
        "proposal exceeds its leaf budget" =>
            () -> buffered([(0, (1, 2)), (0, (3, 2))], 1; cap = 9),
    )
end

@testset "A record of the selected cells must be complete and consistent" begin
    manual = H._ace_manual_selection()
    curvature = (; kind = :multilevel_curvature, refine_threshold = 2.0, coarsen_threshold = 1.0)
    check(changes) = H._ace_selection_check(merge(manual, changes), Float64)
    @test check((;)) === check((; curvature..., max_level = 3)) === nothing
    @test check((; curvature..., refine_threshold = 0.0, coarsen_threshold = 0.0)) === nothing
    check_inputs(
        "selection schema differs" => () -> check((; extra = 1)),
        "selection counts are invalid" => () -> check((; coarsened = -1)),
        "manual adaptive composite selection has tag metadata" => () -> check((; buffer = 1)),
        "hysteresis thresholds are invalid" =>
            () -> check((; curvature..., coarsen_threshold = 2.0)),
        "unsupported adaptive composite selection kind" => () -> check((; kind = :gradient)),
    )
end
