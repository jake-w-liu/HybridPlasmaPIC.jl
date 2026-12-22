using HybridPlasmaPIC, PencilArrays, PencilFFTs, MPI, Test

# Helpers shared by the Maxwell, EMPIC and hybrid repartition files, which
# test_distributed_models_core.jl includes in that order. The global observation
# of the fixed 4^3 grid is test-only: each field sample and marker ID has one
# contributor, so an unsigned sum preserves its bits.
Base.@nospecializeinfer function _repartition_global_bits(
    @nospecialize(arrays),
    @nospecialize(species),
    components,
    comm,
)
    fields = zeros(UInt64, 4, 4, 4, components)
    particles = zeros(UInt64, 9, 64)
    for (c, array) in enumerate(arrays)
        field = PencilArrays.global_view(array)
        for I in CartesianIndices(field)
            fields[Tuple(I)..., c] = reinterpret(UInt64, field[I])
        end
    end
    for ps in species, (p, id) in enumerate(ps.id)
        for d = 1:3
            particles[d, id] = reinterpret(UInt64, ps.x[d][p])
            particles[d+3, id] = reinterpret(UInt64, ps.v[d][p])
        end
        particles[7, id] = reinterpret(UInt64, ps.weight[p])
        particles[8, id] = UInt64(ps.tag[p])
        particles[9, id] += 1
    end
    return MPI.Allreduce(fields, +, comm), MPI.Allreduce(particles, +, comm)
end

function _maxwell_repartition_bits(model, comm)
    arrays = model === nothing ? () : (model.fields.E..., model.fields.B...)
    return first(_repartition_global_bits(arrays, (), 6, comm))
end

# Every saved array is in logical order, so rewriting a file keeps its arrays.
_repartition_reorder(state) = (state.permutation, copy)

# One collective load: the rejecting rank sees ArgumentError, the others
# ErrorException; success returns nothing.
function _repartition_load_error(model, directory)
    try
        load_mpi_checkpoint!(model, directory; repartition = true)
        return nothing
    catch err
        err isa Union{ArgumentError,ErrorException} || rethrow()
        return err
    end
end

# Continuation after a changed-layout restore: weights, tags and counts are
# exact; fields, positions and velocities agree within pencil-layout rounding.
function _repartition_continuation_check(continued, expected)
    @test continued[2][7:9, :] == expected[2][7:9, :]
    for (dest, reference) in
        ((continued[1], expected[1]), (continued[2][1:6, :], expected[2][1:6, :]))
        values, oracle = reinterpret(Float64, dest), reinterpret(Float64, reference)
        @test maximum(abs, values .- oracle) <= 2048eps(Float64) * max(1, maximum(abs, oracle))
    end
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
            manifest_path = joinpath(directory, ext._PENCIL_MAXWELL_POLICY.manifest)
            manifest = ext._pencil_maxwell_manifest(manifest_path, source, half)
            path = joinpath(directory, manifest.generation, manifest.rank_files[1])
            state = ext._pencil_checkpoint_rank_state(path, manifest.rank_sha256[1], ext._PENCIL_MAXWELL_POLICY.label)
            order, reorder = _repartition_reorder(state)
            data = (E = map(reorder, state.fields.E), B = map(reorder, state.fields.B))
            permuted = merge(
                state,
                (permutation = order, parent_size = size(data.E[1]), fields = data),
            )
            HybridPlasmaPIC._atomic_serialize(path, permuted)
            hashes =
                Base.setindex(manifest.rank_sha256, ext._pencil_checkpoint_file_digest(path, ext._PENCIL_MAXWELL_POLICY.label), 1)
            HybridPlasmaPIC._atomic_serialize(
                manifest_path,
                ext._pencil_checkpoint_envelope(merge(manifest, (rank_sha256 = hashes,)), ext._PENCIL_MAXWELL_POLICY),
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
        err = _repartition_load_error(model, directory)
        # Every rank whose pencil overlaps the first saved one checks the damaged file.
        ext = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICPencilFFTSExt)
        saved = ext._pencil_maxwell_manifest(
            joinpath(directory, ext._PENCIL_MAXWELL_POLICY.manifest),
            model,
            MPI.Comm_size(comm);
            repartition = true,
        ).owned_ranges[1]
        box = PencilArrays.range_local(first(fields), PencilArrays.LogicalOrder())
        overlaps = !any(isempty, map(intersect, box, saved))
        @test err isa (overlaps ? ArgumentError : ErrorException)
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
