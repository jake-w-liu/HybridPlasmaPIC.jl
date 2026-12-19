using HybridPlasmaPIC
using Test

@testset "fully periodic 3D pencil decomposition" begin
    dec = PencilDecomposition3D((17, 19, 23), (3, 4))
    @test pencil_decomposition((17, 19, 23), (3, 4)) == dec
    @test pencil_nranks(dec) == 12
    @test pencil_rank_coords(dec, 1) == (1, 1)
    @test pencil_rank_coords(dec, 5) == (2, 2)
    @test pencil_rank_index(dec, (3, 4)) == 12
    @test_throws ArgumentError pencil_rank_coords(dec, 0)
    @test_throws ArgumentError pencil_rank_index(dec, (4, 1))
    @test_throws ArgumentError pencil_rank_index(dec, (1,))
    @test_throws ArgumentError pencil_owner(dec, (1, 1))

    for orientation in (:x, :y, :z)
        axes = pencil_orientation_axes(orientation)
        # Every global index is owned exactly once.
        seen = falses(dec.n)
        for rank = 1:pencil_nranks(dec)
            ranges = pencil_bounds(dec, rank, orientation)
            @test ranges[axes.full_axis] == 1:dec.n[axes.full_axis]
            @test pencil_local_size(dec, rank, orientation) == map(length, ranges)
            @test !any(view(seen, ranges...))
            seen[ranges...] .= true
            owners = [pencil_owner(dec, Tuple(I), orientation) for I in CartesianIndices(ranges)]
            @test all(==(rank), owners)
        end
        @test all(seen)
        @test pencil_owner(dec, (dec.n[1] + 1, 1, 1), orientation) ==
              pencil_owner(dec, (1, 1, 1), orientation)
        @test pencil_owner(dec, (1, dec.n[2] + 2, 1), orientation) ==
              pencil_owner(dec, (1, 2, 1), orientation)
        @test pencil_owner(dec, (1, 1, -1), orientation) ==
              pencil_owner(dec, (1, 1, dec.n[3] - 1), orientation)
    end
end

@testset "pencil decomposition validation" begin
    huge = big(typemax(Int)) + 1
    @test_throws ArgumentError PencilDecomposition3D((8, 8), (2, 2))
    @test_throws ArgumentError PencilDecomposition3D((8, 8, 8), (0, 2))
    @test_throws ArgumentError PencilDecomposition3D((8, 8, 8), (2, 0))
    @test_throws ArgumentError PencilDecomposition3D((8, 8, 8), (9, 2))
    @test_throws ArgumentError PencilDecomposition3D((8, 8, 8), (2, 9))
    @test_throws ArgumentError PencilDecomposition3D((huge, 8, 8), (2, 2))
    @test_throws ArgumentError PencilDecomposition3D((8, 8, 8), (huge, 2))
    # Oversized pencil_rank_index/pencil_owner inputs: test_rank_classification.jl.
    @test_throws ArgumentError pencil_rank_coords(PencilDecomposition3D((8, 8, 8), (2, 2)), huge)
    @test_throws ArgumentError PencilDecomposition3D(
        (8, 8, 8),
        (2, 2);
        periodic = (true, false, true),
    )
end
