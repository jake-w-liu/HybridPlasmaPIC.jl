# A Fourier grid for some of the ranks, when 4 ranks are more than the cells admit.
using HybridPlasmaPIC, Test, Main.TestSupport
include("../support/pencil_fields.jl")

@testset "The largest process grid that fits is chosen" begin
    for ranks = 1:32, n in ((1, 3, 3), (4, 3, 5), (8, 8, 2), (7, 5, 3))
        # The two divided axes hold n[2] and n[3] cells, and n[1] and n[2] in the last stage.
        limits = (min(n[1], n[2]), min(n[2], n[3]))
        p, q = EXT._active_fourier_process_grid(ranks, n, nothing)
        fits = (a * b for a = 1:limits[1], b = 1:limits[2] if a * b <= ranks)
        @test p * q == maximum(fits) && p <= limits[1] && q <= limits[2]
    end
end

# These cells admit three ranks, one for each layer along z.
use(f; options...) = with_active_distributed_fourier_grid(f, (1, 3, 3), (1.0, 1.0, 3.0); options...)

@testset "Three ranks share the grid and the fourth stays idle" begin
    kept = MPI.Comm[]
    result = use() do grid, place
        shared = (place.parent_rank, place.parent_size, place.active_count, place.process_grid)
        @test shared == (RANK, 4, 3, (1, 3))
        if RANK == 3
            @test (grid, place.active_rank, place.active_comm) == (nothing, nothing, nothing)
            @test place.owned == (1:0, 1:0, 1:0)
        else
            @test place.active_rank == MPI.Comm_rank(place.active_comm) == RANK
            @test place.owned == (1:1, 1:3, (RANK+1):(RANK+1))
            topology = PencilArrays.topology(PencilArrays.pencil(grid.physical))
            append!(kept, (place.active_comm, topology.comm, topology.subcomms...))
            wave = fill_cells!(cell -> sinpi(2cell[3] / 3), distributed_field(grid))
            slope = deriv(wave, grid, 3)
            @test largest_error(cell -> 2pi / 3 * cospi(2cell[3] / 3), slope) <= 16eps()
        end
        return 10RANK
    end
    @test result == 10RANK
    # The scope frees the communicators of the active ranks, of their grid and of its two axes.
    @test kept == fill(MPI.COMM_NULL, RANK == 3 ? 0 : 4)
    @test use((_, place) -> place.active_count; process_grid = (1, 2)) == 2
end

@testset "An error on an active or an idle rank reaches all ranks" begin
    for origin in (1, 3)
        broken(_, _) = RANK == origin && error("broken")
        @test_throws on_rank(origin, "broken") use(broken)
    end
    check_inputs(
        "needs more than 4 parent ranks" => () -> use(Returns(0); process_grid = (3, 2)),
        "produces an empty pencil partition" => () -> use(Returns(0); process_grid = (2, 1)),
        "must accept the grid and rank placement" => () -> use(() -> 0),
    )
end
