using HybridPlasmaPIC, PencilArrays, PencilFFTs, MPI, Test

# Independent test-only global observation on the 4^3 lattice. Each raw
# sample and each particle-ID column has one contributor.
Base.@nospecializeinfer function _hybrid_repartition_bits(
    @nospecialize(model),
    @nospecialize(species),
    comm,
)
    fields = zeros(UInt64, 4, 4, 4, 18)
    particles = zeros(UInt64, 9, 64)
    if model !== nothing
        f = model.fields
        for (c, array) in
            enumerate((f.B..., f.E..., f.n, f.ui..., f.pe, f.J..., f.gradp..., f.ninv))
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

function _hybrid_write_rank_fixture(path, manifest_path, manifest, state, ext)
    HybridPlasmaPIC._atomic_serialize(path, state)
    hashes = Base.setindex(manifest.rank_sha256, ext._pencil_hybrid_file_digest(path), 1)
    updated = merge(manifest, (rank_sha256 = hashes,))
    HybridPlasmaPIC._atomic_serialize(manifest_path, ext._pencil_hybrid_envelope(updated))
    return nothing
end

@testset "Actual-pencil isothermal hybrid restore across rank layouts" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    half = MPI.Comm_size(comm) ÷ 2
    source_comm = MPI.Comm_split(comm, rank < half ? 0 : nothing, rank)
    directory = MPI.bcast(rank == 0 ? mktempdir() : "", 0, comm)
    n, L = (4, 4, 4), (1.0, 1.0, 1.0)
    physics = HybridModel(IsothermalElectrons(1 / 8); nfloor = 1 / 16)
    source, source_species = nothing, nothing
    try
        if rank < half
            grid = distributed_fourier_grid(n, L; comm = source_comm)
            source_species = _pencil_charged_species(source_comm)
            source = distributed_hybrid(grid, source_species, physics)
            _pencil_fill_mode!(source.fields.B[3], i -> 1 / 8 + sinpi(i[1] / 2) / 64)
            init!(source, source_species)
            step!(source, source_species, 1 / 32; NB = 2)
            save_mpi_checkpoint(directory, source)
        end
        MPI.Barrier(comm)
        expected = _hybrid_repartition_bits(source, source_species, comm)
        @test any(!iszero, reinterpret(Float64, expected[1][:, :, :, 8:10]))
        @test any(!iszero, reinterpret(Float64, expected[1][:, :, :, 15:17]))
        species = [ParticleSet{3,Float64}(0; q = 1, m = 1)]
        model = distributed_hybrid(distributed_fourier_grid(n, L; comm), species, physics)
        f = model.fields
        fields = (f.B..., f.E..., f.n, f.ui..., f.pe, f.J..., f.gradp..., f.ninv)
        parents, owner = map(parent, fields), only(species)
        phase = (
            model.initialized,
            model.primed,
            model.last_dt,
            model.time,
            model.step,
            model._floor_count,
        )
        caches = (model._species_scalars, model._population_counts)
        model.time[], model.step[], model._floor_count[] = NaN, -1, 3
        fill!(model._population_counts, -1)
        before = _pencil_boundary(fields, species, phase, caches)
        @test_throws ArgumentError load_mpi_checkpoint!(model, directory)

        fixture = if rank == 0
            ext = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICPencilFFTSExt)
            manifest_path = joinpath(directory, ext._PENCIL_HYBRID_MANIFEST)
            manifest = ext._pencil_hybrid_manifest(manifest_path, source, half)
            path = joinpath(directory, manifest.generation, manifest.rank_files[1])
            state = ext._pencil_hybrid_rank_state(path, manifest.rank_sha256[1])
            inverse = ntuple(d -> findfirst(==(d), state.permutation)::Int, 3)
            order = (2, 3, 1)
            reorder(array) = permutedims(permutedims(array, inverse), order)
            data = map(
                value -> value isa Tuple ? map(reorder, value) : reorder(value),
                state.fields,
            )
            permuted =
                merge(state, (permutation = order, parent_size = size(data.n), fields = data))
            density = copy(data.n)
            density[1] = model.nfloor / 2
            inadmissible = merge(permuted, (fields = merge(data, (n = density,)),))
            _hybrid_write_rank_fixture(path, manifest_path, manifest, inadmissible, ext)
            (path, manifest_path, manifest, permuted, ext)
        else
            nothing
        end
        box = MPI.bcast(rank == 0 ? fixture[3].owned_ranges[1] : nothing, 0, comm)
        owned = PencilArrays.range_local(f.n, PencilArrays.LogicalOrder())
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
            marker =
                overlaps ? "density must be finite and at least nfloor" : "failed on another rank"
            @test occursin(marker, sprint(showerror, caught))
        end
        @test isequal(_pencil_boundary(fields, species, phase, caches), before)
        MPI.Barrier(comm)
        fixture === nothing || _hybrid_write_rank_fixture(fixture...)
        MPI.Barrier(comm)

        @test load_mpi_checkpoint!(model, directory; repartition = true) === model
        @test model.initialized[] && model.primed[] && iszero(model._floor_count[])
        @test model.step[] == 1 && model.time[] == model.last_dt[] == 1 / 32
        @test _hybrid_repartition_bits(model, species, comm) == expected
        @test only(model.owners) === owner && only(model._population_counts) == length(owner.weight)
        @test all(i -> parent(fields[i]) === parents[i], 1:18)
        _pencil_inventory(species, f.n, comm)

        source !== nothing && step!(source, source_species, 3 / 128; NB = 2)
        expected_next = _hybrid_repartition_bits(source, source_species, comm)
        step!(model, species, 3 / 128; NB = 2)
        continued = _hybrid_repartition_bits(model, species, comm)
        @test model.step[] == 2 && model.time[] == 7 / 128 && model.last_dt[] == 3 / 128
        @test continued[2][7:9, :] == expected_next[2][7:9, :]
        for (dest, reference) in
            ((continued[1], expected_next[1]), (continued[2][1:6, :], expected_next[2][1:6, :]))
            values, oracle = reinterpret(Float64, dest), reinterpret(Float64, reference)
            @test maximum(abs, values .- oracle) <= 2048eps(Float64) * max(1, maximum(abs, oracle))
        end
        _pencil_inventory(species, f.n, comm)
    finally
        MPI.Barrier(comm)
        rank == 0 && rm(directory; recursive = true)
        rank < half && MPI.free(source_comm)
    end
end
