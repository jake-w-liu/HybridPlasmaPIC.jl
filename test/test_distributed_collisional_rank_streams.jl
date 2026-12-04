using HybridPlasmaPIC, PencilArrays, PencilFFTs, MPI, Test

# This reader is included by test_distributed_models_extended.jl after its shared
# pencil helpers. Stock collision streams are rank-owned. A changed layout must
# use the declared SHA-256 reseed; identical ordered ownership resumes bitwise.

# One ion and one electron share every cell, with nonzero relative velocity,
# so each positive step draws from every owning rank's stream. Equal dyadic
# weights give exact physical neutrality with zero background.
function _crs_species(comm)
    count = MPI.Comm_rank(comm) == 0 ? 64 : 0
    ions = ParticleSet{3,Float64}(count; q = 1, m = 1)
    electrons = ParticleSet{3,Float64}(count; q = -1, m = 1)
    if count > 0
        p = 0
        for k = 0:3, j = 0:3, i = 0:3
            p += 1
            for (ps, offset, polarity) in ((ions, 3 / 8, 1), (electrons, 5 / 8, -1))
                ps.x[1][p] = (i + offset) / 4
                ps.x[2][p] = (j + offset) / 4
                ps.x[3][p] = (k + offset) / 4
                ps.v[1][p] = polarity * (i - 3 / 2) / 4
                ps.v[2][p] = (j - 3 / 2) / 4
                ps.v[3][p] = -polarity * (k - 3 / 2) / 4
                ps.weight[p] = 1 / 64
                ps.id[p], ps.tag[p] = UInt64(p), UInt32(p)
            end
        end
    end
    return [ions, electrons]
end

function _crs_model(comm, species, seed)
    grid = distributed_fourier_grid((4, 4, 4), (1.0, 1.0, 1.0); comm)
    inner = distributed_electrostatic_pic(grid, species; grid_dc = :project)
    return distributed_collisional_electrostatic_pic(
        inner,
        species;
        dt = 1 / 32,
        rng = HybridPlasmaPIC.Random.Xoshiro(seed),
        coulomb_log = 1.0,
        epsilon0 = 1.0,
        weight_to_number = 1.0,
    )
end

function _crs_empty()
    ions = ParticleSet{3,Float64}(0; q = 1, m = 1)
    electrons = ParticleSet{3,Float64}(0; q = -1, m = 1)
    return [ions, electrons]
end

# Global field samples and per-ID particle records; each has one contributor.
Base.@nospecializeinfer function _crs_bits(@nospecialize(st), comm)
    fields = zeros(UInt64, 4, 4, 4, 4)
    particles = zeros(UInt64, 9, 64, 2)
    if st !== nothing
        for (c, array) in enumerate((st.inner.E..., st.inner.rho))
            field = PencilArrays.global_view(array)
            for I in CartesianIndices(field)
                fields[Tuple(I)..., c] = reinterpret(UInt64, field[I])
            end
        end
        for (s, ps) in enumerate(st.species), (p, id) in enumerate(ps.id)
            for d = 1:3
                particles[d, id, s] = reinterpret(UInt64, ps.x[d][p])
                particles[d+3, id, s] = reinterpret(UInt64, ps.v[d][p])
            end
            particles[7, id, s] = reinterpret(UInt64, ps.weight[p])
            particles[8, id, s] = UInt64(ps.tag[p])
            particles[9, id, s] += 1
        end
    end
    return MPI.Allreduce(fields, +, comm), MPI.Allreduce(particles, +, comm)
end

function _crs_manifest(directory)
    path = joinpath(directory, "pencil_collisional_electrostatic_manifest.ser")
    envelope = HybridPlasmaPIC.Serialization.deserialize(path)
    @test bytes2hex(HybridPlasmaPIC.SHA.sha256(envelope.payload)) == envelope.sha256
    return HybridPlasmaPIC.Serialization.deserialize(IOBuffer(envelope.payload))
end

# Independent restatement of the documented version-1 key bytes.
function _crs_oracle_seed(manifest, destination_ranks, destination_rank)
    key = UInt8[]
    domain = "HybridPlasmaPIC rank stream redistribution v1"
    for text in (domain, "pencil_collisional_electrostatic_manifest", manifest.generation)
        append!(key, Vector{UInt8}(text))
        push!(key, 0x00)
    end
    for rank_digest in manifest.rank_sha256
        append!(key, hex2bytes(rank_digest))
    end
    for word in (length(manifest.rank_sha256), destination_ranks, destination_rank)
        append!(key, reinterpret(UInt8, [hton(UInt64(word))]))
    end
    digest = HybridPlasmaPIC.SHA.sha256(key)
    return parse(UInt128, bytes2hex(digest[1:16]); base = 16)
end

function _crs_first_draws(st, comm)
    draws = zeros(UInt64, MPI.Comm_size(comm))
    draws[MPI.Comm_rank(comm)+1] = rand(copy(st.rng), UInt64)
    return MPI.Allreduce(draws, +, comm)
end

@testset "Actual-pencil stock collision streams across rank layouts" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    nranks = MPI.Comm_size(comm)
    half = nranks ÷ 2
    source_comm = MPI.Comm_split(comm, rank < half ? 0 : nothing, rank)
    directory = MPI.bcast(rank == 0 ? mktempdir() : "", 0, comm)
    same_directory = MPI.bcast(rank == 0 ? mktempdir() : "", 0, comm)
    policy = :sha256_destination_rank_reseed_v1
    ext = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICPencilFFTSExt)
    source = nothing
    try
        if rank < half
            source_species = _crs_species(source_comm)
            source_rank = MPI.Comm_rank(source_comm)
            source = _crs_model(source_comm, source_species, 20261204 + source_rank)
            init!(source, source_species)
            step!(source, source_species, 1 / 32)
            step!(source, source_species, 1 / 32)
            save_mpi_checkpoint(directory, source)
        end
        MPI.Barrier(comm)
        expected = _crs_bits(source, comm)
        @test all(==(1), expected[2][9, :, :])
        manifest = _crs_manifest(directory)
        @test manifest.rng_algorithm === HybridPlasmaPIC.Random.Xoshiro
        @test manifest.inner_config.nranks == length(manifest.rank_sha256) == half
        saved_streams = map(manifest.rank_files) do file
            path = joinpath(directory, manifest.generation, file)
            HybridPlasmaPIC.Serialization.deserialize(path).rng
        end
        saved_draws = [rand(copy(stream), UInt64) for stream in saved_streams]

        # Pure admission: the global policy needs and accepts no redistribution.
        admit = ext._pencil_collision_redistribution_policy
        global_state = (collision_seed = UInt64(1),)
        @test admit(global_state, true, nothing) === nothing
        @test admit(global_state, false, nothing) === nothing
        @test_throws ArgumentError admit(global_state, true, policy)
        @test_throws ArgumentError admit(global_state, false, policy)
        stock_state = (collision_seed = nothing,)
        @test admit(stock_state, true, policy) === policy
        @test_throws ArgumentError admit(stock_state, true, nothing)
        @test_throws ArgumentError admit(stock_state, true, String(policy))
        options = (repartition = true, rng_redistribution = policy)

        species = _crs_empty()
        st = _crs_model(comm, species, 7000 + rank)
        inner = st.inner
        fields = (inner.E..., inner.rho)
        phase = (inner.initialized, inner.primed, inner.last_dt, inner.time, inner.step)
        caches = (inner._species_scalars,)
        function snapshot()
            boundary = _pencil_boundary(fields, species, phase, caches)
            streams = (copy(st.rng), copy(st.candidate_rng))
            return (boundary, streams, st.phase, st.source_time, st.source_count)
        end
        before = snapshot()

        # (1) Stock repartition without the declared policy rejects on every
        # rank before any IO; streams, fields, particles and clocks persist.
        rejected = try
            load_mpi_checkpoint!(st, directory; repartition = true)
            nothing
        catch err
            err
        end
        message = rejected isa ArgumentError ? sprint(showerror, rejected) : ""
        @test rejected isa ArgumentError
        @test occursin("requires rng_redistribution", message)
        @test isequal(snapshot(), before)
        @test_throws ArgumentError load_mpi_checkpoint!(st, directory)
        @test isequal(snapshot(), before)
        stray = (rng_redistribution = policy,)
        @test_throws ArgumentError load_mpi_checkpoint!(st, directory; stray...)
        @test isequal(snapshot(), before)
        invalid = (repartition = true, rng_redistribution = :rank_local)
        @test_throws ArgumentError load_mpi_checkpoint!(st, directory; invalid...)
        @test isequal(snapshot(), before)

        # (2) Changed layout: the documented SHA-256 seed, distinct per rank and
        # different from every saved rank stream. Physical records are exact.
        @test load_mpi_checkpoint!(st, directory; options...) === st
        oracle = HybridPlasmaPIC.Random.Xoshiro(_crs_oracle_seed(manifest, nranks, rank))
        @test st.rng == oracle && st.candidate_rng == oracle
        @test st.rng !== st.candidate_rng
        draws = _crs_first_draws(st, comm)
        @test allunique(draws)
        @test isdisjoint(draws, saved_draws)
        @test _crs_bits(st, comm) == expected
        @test st.phase === :ready && st.source_count == 2 && st.inner.step[] == 2
        @test st.source_time == st.inner.time[] == 1 / 16

        # (3) Repeating the load reproduces the same streams. The key binds
        # every rank checksum and the destination rank.
        rand(st.rng, UInt64)
        @test load_mpi_checkpoint!(st, directory; options...) === st
        @test st.rng == oracle && st.candidate_rng == oracle
        @test _crs_bits(st, comm) == expected
        digests = collect(manifest.rank_sha256)
        digests[1] = string(digests[1][1] == '0' ? '1' : '0', digests[1][2:end])
        altered = merge(manifest, (rank_sha256 = Tuple(digests),))
        reference = _crs_oracle_seed(manifest, nranks, rank)
        @test _crs_oracle_seed(altered, nranks, rank) != reference
        @test _crs_oracle_seed(manifest, nranks, (rank + 1) % nranks) != reference

        # (4) Identical ordered ownership resumes each saved stream bitwise and
        # one later step matches the default matching-layout restore bitwise.
        save_mpi_checkpoint(same_directory, st)
        saved_stream = copy(st.rng)
        same_species = _crs_empty()
        same = _crs_model(comm, same_species, 9000 + rank)
        @test load_mpi_checkpoint!(same, same_directory; options...) === same
        @test same.rng == saved_stream && same.candidate_rng == saved_stream
        rand(st.rng, UInt64)
        @test load_mpi_checkpoint!(st, same_directory) === st
        @test st.rng == saved_stream
        restored = _crs_bits(st, comm)
        @test restored == expected
        @test _crs_bits(same, comm) == restored
        step!(st, species, 1 / 32)
        step!(same, same_species, 1 / 32)
        @test st.rng == same.rng && st.rng != saved_stream
        @test same.source_count == st.source_count == 3
        continued = _crs_bits(st, comm)
        @test _crs_bits(same, comm) == continued
        # (5) Exact count and per-species ID multiset survive the continuation.
        @test all(==(1), continued[2][9, :, :])
    finally
        MPI.Barrier(comm)
        if rank == 0
            rm(directory; recursive = true)
            rm(same_directory; recursive = true)
        end
        rank < half && MPI.free(source_comm)
    end
end
