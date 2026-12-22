# The choice of a process grid that spreads particles evenly over 4 ranks.
using HybridPlasmaPIC, Test, Main.TestSupport
include("../support/pencil_fields.jl")

# In the default layout, each rank holds two of the four cells along y and along z.
const GRID = distributed_fourier_grid((4, 4, 4), (4.0, 4.0, 4.0))
const ALONG_Z, ALONG_Y = CartesianIndices((1:1, 1:1, 1:4)), CartesianIndices((1:1, 1:4, 1:1))

# One particle in the middle of each of these cells that belongs to this rank.
function particles(cells)
    mine = CartesianIndices(PencilArrays.global_view(distributed_field(GRID)))
    held = filter(in(mine), vec(cells))
    ps = ParticleSet{3,Float64}(length(held))
    foreach(d -> ps.x[d] .= getindex.(held, d) .- 0.5, 1:3)
    return ps
end

@testset "The plan lowers the largest number of particles on a rank" begin
    plan(cells...) = pencil_rebalance_plan(GRID, [particles(c) for c in cells])
    # The names of the results, in this order.
    names = (:process_grid, :previous_process_grid, :previous_max_markers, :max_markers)
    result(values...) = NamedTuple{(names..., :total_markers, :changed)}(values)
    # Particles along z lie on two ranks at first, and on four if z alone is divided.
    @test plan(ALONG_Z) == result((1, 4), (2, 2), 2, 1, 4, true)
    @test plan(ALONG_Y) == result((4, 1), (2, 2), 2, 1, 4, true)
    # With both kinds, one rank holds 4 particles now and would hold 5 in the other layouts.
    @test plan(ALONG_Z, ALONG_Y) == result((2, 2), (2, 2), 4, 4, 8, false)
    # An even load has the same maximum in every layout, so the present one stays.
    @test plan(CartesianIndices((4, 4, 4))) == result((2, 2), (2, 2), 16, 16, 64, false)
    # The transforms also divide the first axis, whose single cell admits one process.
    @test EXT._pencil_rebalance_candidates(4, (1, 4, 4)) == [(1, 4)]
end

@testset "Every rank reports particles that no rank should hold" begin
    function damaged(change!)
        ps = particles(ALONG_Z) # Rank 1 holds the third and the fourth.
        RANK == 1 && change!(ps)
        return () -> pencil_rebalance_plan(GRID, [ps])
    end
    uneven = (; partitions = ([1:4], [1:1, 2:4], [1:4]))
    divided = (; partitions = ([1:2, 3:4], [1:4], [1:4]))
    check_inputs(
        on_rank(1, "requires canonical particle positions") => damaged(ps -> ps.x[3][1] = 4),
        on_rank(1, "particles on their anchor owners") => damaged(ps -> ps.x[3][1] = 0.5),
        on_rank(1, "positions differ in length") => damaged(ps -> pop!(ps.x[2])),
        "differ from the FFT block partition" =>
            () -> EXT._pencil_rebalance_current_grid(uneven, (4, 4, 4)),
        "first axis to be undecomposed" =>
            () -> EXT._pencil_rebalance_current_grid(divided, (4, 4, 4)),
    )
end
