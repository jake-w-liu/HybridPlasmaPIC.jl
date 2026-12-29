using HybridPlasmaPIC, Test, Main.TestSupport

@testset "The pencils of each orientation cover every cell once" begin
    n = (5, 4, 7)
    dec = pencil_decomposition((Int32(5), 4, UInt8(7)), (2, 3))
    @test (dec.n, dec.ranks) == (n, (2, 3))
    @test pencil_nranks(dec) == 6
    @test [pencil_rank_coords(dec, r) for r = 1:6] == vec([(p, q) for p = 1:2, q = 1:3])
    @test all(pencil_rank_index(dec, pencil_rank_coords(dec, r)) == r for r = 1:6)

    for (axis, name, split) in ((1, :x, (2, 3)), (2, :y, (1, 3)), (3, :z, (1, 2)))
        @test pencil_orientation_axes(name) == (full_axis = axis, split_axes = split)
        owner = zeros(Int, n)
        for rank = 1:6
            cells = pencil_bounds(dec, rank, name)
            @test cells[axis] == 1:n[axis]
            @test pencil_local_size(dec, rank, Val(name)) == length.(cells)
            # The two split axes are shared out as evenly as whole cells allow.
            shares = ntuple(d -> n[split[d]] / dec.ranks[d], 2)
            @test all(abs(length(cells[split[d]]) - shares[d]) < 1 for d = 1:2)
            @test all(iszero, view(owner, cells...))
            owner[cells...] .= rank
        end
        # Cells outside the grid are periodic images.
        for image in (0, -3)
            owned(I) = pencil_owner(dec, Tuple(I) .+ image .* n, name) == owner[I]
            @test all(owned, CartesianIndices(n))
        end
    end
end

@testset "Pencil cuts and owners at the Int limit" begin
    n = typemax(Int)
    dec = PencilDecomposition3D((n, n, n), (3, 2))
    for orientation in (:x, :y, :z), rank = 1:6
        bounds = pencil_bounds(dec, rank, orientation)
        axes = pencil_orientation_axes(orientation).split_axes
        coords = (mod1(rank, 3), cld(rank, 3))
        for (axis, k, parts) in zip(axes, coords, dec.ranks)
            @test first(bounds[axis]) == fld(big(k - 1) * n, parts) + 1
            @test last(bounds[axis]) == fld(big(k) * n, parts)
        end
        @test pencil_owner(dec, map(first, bounds), orientation) == rank
        @test pencil_owner(dec, map(last, bounds), orientation) == rank
    end
    line = PencilDecomposition3D((n, n, 1), (n, 1))
    @test pencil_bounds(line, n)[2] == n:n
    @test pencil_owner(line, (1, 0, 1)) == n
    m = 1 << (Sys.WORD_SIZE ÷ 2)
    @test_throws "total rank count must fit" PencilDecomposition3D((m, m, m), (m, m))
    @test_throws ArgumentError PencilDecomposition3D((4, 4, 4), (0, 1), (true, true, true))
    @test_throws ArgumentError PencilDecomposition3D((4, 4, 4), (1, 1), (true, false, true))
end

@testset "Invalid pencil decompositions are rejected" begin
    dec = PencilDecomposition3D((4, 4, 4), (2, 2))
    check_inputs(
        "exactly three grid sizes, got 2" => () -> PencilDecomposition3D((4, 4), (2, 2)),
        "exactly two pencil rank dimensions, got 1" => () -> PencilDecomposition3D((4, 4, 4), (2,)),
        "grid sizes must be integers" => () -> PencilDecomposition3D((4, 4, 4.0), (2, 2)),
        "rank dimensions must be integers" => () -> PencilDecomposition3D((4, 4, 4), (2, 2.0)),
        "n[2] must be a positive integer" => () -> PencilDecomposition3D((4, 0, 4), (2, 2)),
        "ranks[1] must be a positive integer" => () -> PencilDecomposition3D((4, 4, 4), (0, 2)),
        "requires a fully periodic 3-D domain" =>
            () -> PencilDecomposition3D((4, 4, 4), (2, 2); periodic = (true, false, true)),
        "first pencil rank dimension 5 exceeds" => () -> PencilDecomposition3D((4, 9, 9), (5, 1)),
        "second pencil rank dimension 5 exceeds" => () -> PencilDecomposition3D((9, 9, 4), (1, 5)),
        "pencil rank must be in 1:4, got 5" => () -> pencil_bounds(dec, 5),
        "are outside 1:(2, 2)" => () -> pencil_rank_index(dec, (3, 1)),
        "coordinates must have length 2" => () -> pencil_rank_index(dec, (1, 1, 1)),
        "coordinates must be integers" => () -> pencil_rank_index(dec, (1, 1.0)),
        "index must have length 3" => () -> pencil_owner(dec, (1, 1)),
        "entries must be integers" => () -> pencil_owner(dec, (1, 1, 1.0)),
        "index[3] must fit in Int" => () -> pencil_owner(dec, (1, 1, big(2)^63)),
        "orientation must be :x, :y, or :z, got w" => () -> pencil_bounds(dec, 1, :w),
        "orientation must be :x, :y, or :z, got w" => () -> pencil_bounds(dec, 1, Val(:w)),
    )
end
