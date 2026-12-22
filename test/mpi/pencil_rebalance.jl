# The choice of a process grid that spreads particles evenly over 4 ranks.
using HybridPlasmaPIC, Test, Main.TestSupport
include("../support/pencil_fields.jl")

const N, LENGTHS = (4, 4, 8), (4.0, 2.0, 16.0)
layout(process_grid) = distributed_fourier_grid(N, LENGTHS; process_grid)
# Here each rank holds two of the four cells along y and four of the eight along z.
const GRID = layout((2, 2))
const ALONG_Z, ALONG_Y = CartesianIndices((1:1, 1:1, 1:8)), CartesianIndices((1:1, 1:4, 1:1))

# One particle in the middle of each of these cells that belongs to this rank.
function particles(cells, grid = GRID)
    mine = CartesianIndices(PencilArrays.global_view(distributed_field(grid)))
    held = filter(in(mine), vec(cells))
    ps = ParticleSet{3,Float64}(length(held))
    foreach(d -> ps.x[d] .= (getindex.(held, d) .- 0.5) .* (LENGTHS[d] / N[d]), 1:3)
    return ps
end

@testset "The plan lowers the largest number of particles on a rank" begin
    plan(cells...) = pencil_rebalance_plan(GRID, [particles(c) for c in cells])
    # The names of the results, in this order.
    names = (:process_grid, :previous_process_grid, :previous_max_markers, :max_markers)
    result(values...) = NamedTuple{(names..., :total_markers, :changed)}(values)
    # Particles along z lie on two ranks at first, and on four if z alone is divided.
    @test plan(ALONG_Z) == result((1, 4), (2, 2), 4, 2, 8, true)
    @test plan(ALONG_Y) == result((4, 1), (2, 2), 2, 1, 4, true)
    # With both kinds, one rank holds 6 particles now, as many as it would with (1, 4).
    @test plan(ALONG_Z, ALONG_Y) == result((2, 2), (2, 2), 6, 6, 12, false)
    # On this diagonal, both other layouts give each rank one particle. The first one is taken.
    diagonal = [CartesianIndex(1, i, 2i - 1) for i = 1:4]
    @test plan(diagonal) == result((1, 4), (2, 2), 2, 1, 4, true)
    # An even load has the same maximum in every layout, so the present one stays.
    for process_grid in ((2, 2), (1, 4))
        grid = layout(process_grid)
        even = pencil_rebalance_plan(grid, [particles(CartesianIndices(N), grid)])
        @test even == result(process_grid, process_grid, 32, 32, 128, false)
    end
    # A transform also divides the first axis like the second and the second like the third, so
    # a short axis limits both numbers of processes.
    candidates(n) = EXT._pencil_rebalance_candidates(4, n)
    @test candidates((1, 4, 4)) == [(1, 4)] && candidates((4, 2, 8)) == [(2, 2)]
end

@testset "Every rank reports particles that no rank should hold" begin
    function damaged(change!)
        ps = particles(ALONG_Z) # Rank 1 holds the last four.
        RANK == 1 && change!(ps)
        return () -> pencil_rebalance_plan(GRID, [ps])
    end
    uneven = (; partitions = ([1:4], [1:1, 2:4], [1:4]))
    divided = (; partitions = ([1:2, 3:4], [1:4], [1:4]))
    check_inputs(
        on_rank(1, "requires canonical particle positions") => damaged(ps -> ps.x[3][1] = 16),
        on_rank(1, "particles on their anchor owners") => damaged(ps -> ps.x[3][1] = 0.5),
        on_rank(1, "positions differ in length") => damaged(ps -> pop!(ps.x[2])),
        "differ from the FFT block partition" =>
            () -> EXT._pencil_rebalance_current_grid(uneven, (4, 4, 4)),
        "first axis to be undecomposed" =>
            () -> EXT._pencil_rebalance_current_grid(divided, (4, 4, 4)),
    )
end
