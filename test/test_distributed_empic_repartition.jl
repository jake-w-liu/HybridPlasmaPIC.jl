using HybridPlasmaPIC, PencilArrays, PencilFFTs, MPI, Test

# This reader is included by test_distributed_models_core.jl. The global
# observation is test-only: one contributor per field sample and marker ID.
Base.@nospecializeinfer function _empic_repartition_bits(
    @nospecialize(model),
    @nospecialize(species),
    comm,
)
    fields = zeros(UInt64, 4, 4, 4, 11)
    particles = zeros(UInt64, 9, 64)
    if model !== nothing
        for (c, array) in
            enumerate((model.E..., model.B..., model.J..., model.rho_n, model.rho_np1))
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
    end
    return MPI.Allreduce(fields, +, comm), MPI.Allreduce(particles, +, comm)
end

# The saved arrays really use the new parent order. Both file and manifest
# digests are regenerated from their bytes. This tests semantic admission.
function _empic_write_rank_fixture(path, manifest_path, manifest, state, ext)
    HybridPlasmaPIC._atomic_serialize(path, state)
    hashes = Base.setindex(manifest.rank_sha256, ext._pencil_empic_file_digest(path), 1)
    updated = merge(manifest, (rank_sha256 = hashes,))
    HybridPlasmaPIC._atomic_serialize(manifest_path, ext._pencil_empic_envelope(updated))
    return nothing
end

@testset "Actual-pencil charged EMPIC restore across rank layouts" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    half = MPI.Comm_size(comm) ÷ 2
    source_comm = MPI.Comm_split(comm, rank < half ? 0 : nothing, rank)
    directory = MPI.bcast(rank == 0 ? mktempdir() : "", 0, comm)
    n, L = (4, 4, 4), (1.0, 1.0, 1.0)
    source, source_species = nothing, nothing
    function make_model(c, species)
        grid = distributed_fourier_grid(n, L; comm = c)
        return distributed_empic(
            grid,
            species;
            grid_dc = :project,
            c = 1.0,
            background_charge = -1.0,
            charge_rtol = 0.0,
        )
    end
    try
        if rank < half
            source_species = _pencil_charged_species(source_comm)
            source = make_model(source_comm, source_species)
            _pencil_fill_mode!(source.E[2], i -> cospi(i[1] / 2) / 64)
            _pencil_fill_mode!(source.B[3], i -> 1 / 8 + sinpi(i[1] / 2) / 64)
            init_empic!(source, source_species)
            step_empic!(source, source_species, 1 / 32)
            save_mpi_checkpoint(directory, source)
        end
        MPI.Barrier(comm)
        expected = _empic_repartition_bits(source, source_species, comm)
        @test any(!iszero, reinterpret(Float64, expected[1][:, :, :, 7:9]))
        @test expected[1][:, :, :, 10] != expected[1][:, :, :, 11]
        species = [ParticleSet{3,Float64}(0; q = 1, m = 1)]
        model = make_model(comm, species)
        fields = (model.E..., model.B..., model.J..., model.rho_n, model.rho_np1)
        parents, owner = map(parent, fields), only(species)
        phase = (model.initialized, model.primed, model.last_dt, model.time, model.step)
        caches = (model._species_scalars, model._population_counts)
        model.time[], model.step[] = NaN, -1
        fill!(model._population_counts, -1)
        before = _pencil_boundary(fields, species, phase, caches)
        @test_throws ArgumentError load_mpi_checkpoint!(model, directory)

        fixture = if rank == 0
            ext = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICPencilFFTSExt)
            manifest_path = joinpath(directory, ext._PENCIL_EMPIC_MANIFEST)
            manifest = ext._pencil_empic_manifest(manifest_path, source, half)
            path = joinpath(directory, manifest.generation, manifest.rank_files[1])
            state = ext._pencil_empic_rank_state(path, manifest.rank_sha256[1])
            inverse = ntuple(d -> findfirst(==(d), state.permutation)::Int, 3)
            order = (2, 3, 1)
            reorder(array) = permutedims(permutedims(array, inverse), order)
            saved = state.fields
            data = (
                E = map(reorder, saved.E),
                B = map(reorder, saved.B),
                J = map(reorder, saved.J),
                rho_n = reorder(saved.rho_n),
                rho_np1 = reorder(saved.rho_np1),
            )
            permuted = merge(
                state,
                (permutation = order, parent_size = size(data.rho_n), fields = data),
            )
            # Valid positive sub-CFL duration, wrong phase for this manifest.
            _empic_write_rank_fixture(
                path,
                manifest_path,
                manifest,
                merge(permuted, (last_dt = 3 / 128,)),
                ext,
            )
            (path, manifest_path, manifest, permuted, ext)
        else
            nothing
        end
        box = MPI.bcast(rank == 0 ? fixture[3].owned_ranges[1] : nothing, 0, comm)
        owned = PencilArrays.range_local(model.rho_np1, PencilArrays.LogicalOrder())
        overlaps = all(d -> !isdisjoint(owned[d], box[d]), 1:3)
        caught = try
            load_mpi_checkpoint!(model, directory; repartition = true)
            nothing
        catch err
            err isa Union{ArgumentError,ErrorException} || rethrow()
            err
        end
        @test caught isa (overlaps ? ArgumentError : ErrorException)
        if caught isa Exception
            message = overlaps ? "rank phase differs from the manifest" : "failed on another rank"
            @test occursin(message, sprint(showerror, caught))
        end
        @test isequal(_pencil_boundary(fields, species, phase, caches), before)
        MPI.Barrier(comm)
        if fixture !== nothing
            path, manifest_path, manifest, permuted, ext = fixture
            records = deepcopy(permuted.species)
            records[1].weight[1] += 1 / 64
            nonneutral = merge(permuted, (species = records,))
            _empic_write_rank_fixture(path, manifest_path, manifest, nonneutral, ext)
        end
        MPI.Barrier(comm)
        # All source files are individually admissible now. The final exact
        # physical-charge collective must still reject publication everywhere.
        @test_throws ArgumentError load_mpi_checkpoint!(model, directory; repartition = true)
        @test isequal(_pencil_boundary(fields, species, phase, caches), before)
        MPI.Barrier(comm)
        fixture === nothing || _empic_write_rank_fixture(fixture...)
        MPI.Barrier(comm)
        @test load_mpi_checkpoint!(model, directory; repartition = true) === model
        @test model.initialized[] && model.primed[]
        @test model.step[] == 1 && model.time[] == model.last_dt[] == 1 / 32
        @test _empic_repartition_bits(model, species, comm) == expected
        @test only(model.owners) === owner && only(model._population_counts) == length(owner.weight)
        @test all(i -> parent(fields[i]) === parents[i], 1:11)
        _pencil_inventory(species, model.rho_np1, comm)
        @test iszero(electromagnetic_diagnostics(model, species).physical_neutrality_residual)

        source !== nothing && step_empic!(source, source_species, 3 / 128)
        expected_next = _empic_repartition_bits(source, source_species, comm)
        step_empic!(model, species, 3 / 128)
        continued = _empic_repartition_bits(model, species, comm)
        @test model.step[] == 2 && model.time[] == 7 / 128 && model.last_dt[] == 3 / 128
        @test continued[2][7:9, :] == expected_next[2][7:9, :]
        for (dest, reference) in
            ((continued[1], expected_next[1]), (continued[2][1:6, :], expected_next[2][1:6, :]))
            values, oracle = reinterpret(Float64, dest), reinterpret(Float64, reference)
            @test maximum(abs, values .- oracle) <= 2048eps(Float64) * max(1, maximum(abs, oracle))
        end
        _pencil_inventory(species, model.rho_np1, comm)
    finally
        MPI.Barrier(comm)
        rank == 0 && rm(directory; recursive = true)
        rank < half && MPI.free(source_comm)
    end
end
