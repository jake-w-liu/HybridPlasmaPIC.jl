using HybridPlasmaPIC, PencilArrays, PencilFFTs, MPI, Test

# The fixed 4^3 test grid is small enough for an independent global observation.
# Each logical sample has one contributor, so an unsigned sum preserves its bits.
Base.@nospecializeinfer function _maxwell_repartition_bits(@nospecialize(model), comm)
    bits = zeros(UInt64, 4, 4, 4, 6)
    if model !== nothing
        for (c, array) in enumerate((model.fields.E..., model.fields.B...))
            field = PencilArrays.global_view(array)
            for I in CartesianIndices(field)
                bits[Tuple(I)..., c] = reinterpret(UInt64, field[I])
            end
        end
    end
    return MPI.Allreduce(bits, +, comm)
end

@testset "Actual-pencil Maxwell restore across rank layouts" begin
    ensure_mpi_initialized!()
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    half = MPI.Comm_size(comm) ÷ 2
    source_comm = MPI.Comm_split(comm, rank < half ? 0 : nothing, rank)
    directory = MPI.bcast(rank == 0 ? mktempdir() : "", 0, comm)
    n, L = (4, 4, 4), (1.0, 1.0, 1.0)
    source = nothing
    try
        if rank < half
            grid = distributed_fourier_grid(n, L; comm = source_comm)
            source = distributed_maxwell_vacuum(grid; c = 1.0)
            for c = 1:3
                E = PencilArrays.global_view(source.fields.E[c])
                B = PencilArrays.global_view(source.fields.B[c])
                for I in CartesianIndices(E)
                    # Each component varies transversely. Different coordinate
                    # dependences distinguish a forward permutation from its inverse.
                    E[I] = c * cospi((I[mod1(c + 1, 3)] - 1) / 2) / 16
                    B[I] = c * sinpi((I[mod1(c + 2, 3)] - 1) / 2) / 32
                end
            end
            step_maxwell!(source, 1 / 32)
            save_mpi_checkpoint(directory, source)
        end
        MPI.Barrier(comm)
        expected = _maxwell_repartition_bits(source, comm)
        model = distributed_maxwell_vacuum(distributed_fourier_grid(n, L; comm); c = 1.0)
        fields = (model.fields.E..., model.fields.B...)
        parents = map(parent, fields)
        time, step = model.time, model.step
        for a in parents
            fill!(a, NaN)
        end
        time[], step[] = NaN, -1
        before = map(copy, parents)
        @test_throws ArgumentError load_mpi_checkpoint!(model, directory)

        # Rewrite the actual stored parent arrays in a non-self-inverse order.
        # Update real digests, then damage one byte after the verified manifest.
        damage = if rank == 0
            ext = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICPencilFFTSExt)
            manifest_path = joinpath(directory, ext._PENCIL_MAXWELL_MANIFEST)
            manifest = ext._pencil_maxwell_manifest(manifest_path, source, half)
            path = joinpath(directory, manifest.generation, manifest.rank_files[1])
            state = ext._pencil_maxwell_rank_state(path, manifest.rank_sha256[1])
            inverse = ntuple(d -> findfirst(==(d), state.permutation)::Int, 3)
            order = (2, 3, 1)
            reorder(array) = permutedims(permutedims(array, inverse), order)
            data = (E = map(reorder, state.fields.E), B = map(reorder, state.fields.B))
            permuted = merge(
                state,
                (permutation = order, parent_size = size(data.E[1]), fields = data),
            )
            HybridPlasmaPIC._atomic_serialize(path, permuted)
            hashes =
                Base.setindex(manifest.rank_sha256, ext._pencil_maxwell_file_digest(path), 1)
            HybridPlasmaPIC._atomic_serialize(
                manifest_path,
                ext._pencil_maxwell_envelope(merge(manifest, (rank_sha256 = hashes,))),
            )
            count = filesize(path)
            open(path, "a") do file
                write(file, UInt8(0))
            end
            (path, count)
        else
            nothing
        end
        MPI.Barrier(comm)
        err = try
            load_mpi_checkpoint!(model, directory; repartition = true)
            nothing
        catch error
            error isa Union{ArgumentError,ErrorException} || rethrow()
            error
        end
        @test err isa (rank == 0 ? ArgumentError : ErrorException)
        @test isequal(map(parent, fields), before) && isnan(time[]) && step[] == -1
        MPI.Barrier(comm)
        if damage !== nothing
            path, count = damage
            open(path, "r+") do file
                truncate(file, count)
            end
        end
        MPI.Barrier(comm)

        @test load_mpi_checkpoint!(model, directory; repartition = true) === model
        @test all(i -> parent(fields[i]) === parents[i], 1:6)
        @test model.time === time && model.step === step && time[] == 1 / 32 && step[] == 1
        @test _maxwell_repartition_bits(model, comm) == expected
        source !== nothing && step_maxwell!(source, 3 / 128)
        reference = reinterpret(Float64, _maxwell_repartition_bits(source, comm))
        step_maxwell!(model, 3 / 128)
        continued = reinterpret(Float64, _maxwell_repartition_bits(model, comm))
        @test time[] == 7 / 128 && step[] == 2
        @test maximum(abs, continued .- reference) <= 512eps(Float64) * maximum(abs, reference)
    finally
        MPI.Barrier(comm)
        rank == 0 && rm(directory; recursive = true)
        rank < half && MPI.free(source_comm)
    end
end
