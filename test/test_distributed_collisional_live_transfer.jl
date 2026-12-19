using HybridPlasmaPIC, PencilArrays, PencilFFTs, MPI, Test

# Included by test_distributed_models_extended.jl after the collisional hybrid and
# rank-stream files, whose particle fixtures it uses. The source keeps running on
# its own layout and is the oracle for the model that received its state.

# Global field samples and per-ID particle records; each has one contributor.
Base.@nospecializeinfer function _clt_bits(@nospecialize(arrays), @nospecialize(species), comm)
    fields = zeros(UInt64, 4, 4, 4, length(arrays))
    particles = zeros(UInt64, 9, 128, 2)
    for (c, array) in enumerate(arrays)
        field = PencilArrays.global_view(array)
        for I in CartesianIndices(field)
            fields[Tuple(I)..., c] = reinterpret(UInt64, field[I])
        end
    end
    for (s, ps) in enumerate(species), (p, id) in enumerate(ps.id)
        for d = 1:3
            particles[d, id, s] = reinterpret(UInt64, ps.x[d][p])
            particles[d+3, id, s] = reinterpret(UInt64, ps.v[d][p])
        end
        particles[7, id, s] = reinterpret(UInt64, ps.weight[p])
        particles[8, id, s] = UInt64(ps.tag[p])
        particles[9, id, s] += 1
    end
    return MPI.Allreduce(fields, +, comm), MPI.Allreduce(particles, +, comm)
end

# Transforms and deposition sums round differently on another layout.
function _clt_difference(a, b)
    values, reference = reinterpret(Float64, a), reinterpret(Float64, b)
    return maximum(abs, values .- reference) / max(1, maximum(abs, reference))
end

_clt_close(a, b) =
    a[2][7:9, :, :] == b[2][7:9, :, :] &&
    _clt_difference(a[1], b[1]) <= 2048eps() &&
    _clt_difference(a[2][1:6, :, :], b[2][1:6, :, :]) <= 2048eps()

function _clt_grids(comm)
    ranks = MPI.Comm_size(comm)
    narrow = max(1, ranks ÷ 4)
    shapes = (narrow, ranks ÷ narrow), (ranks ÷ narrow, narrow)
    return map(shapes) do process_grid
        distributed_fourier_grid((4, 4, 4), (1.0, 1.0, 1.0); comm, process_grid)
    end
end

# Velocity Verlet on the 4^3 unit box from explicit CIC and Fourier sums, with
# q/m = q and a weight of one cell volume. The Nyquist wavenumber counts as zero.
function _clt_corners(x)
    base = floor.(Int, 4 .* x)
    f = 4 .* x .- base
    return map(CartesianIndices((0:1, 0:1, 0:1))) do offset
        o = Tuple(offset)
        CartesianIndex(mod.(base .+ o, 4) .+ 1), prod(ifelse.(o .== 1, f, 1 .- f))
    end
end

function _clt_field(x, q)
    rho, E = zeros(4, 4, 4), zeros(4, 4, 4, 3)
    for p in eachindex(x, q), (I, weight) in _clt_corners(x[p])
        rho[I] += q[p] * weight
    end
    waves, nodes = (0.0, 2pi, 0.0, -2pi), CartesianIndices((0:3, 0:3, 0:3))
    for K in nodes
        k = map(m -> waves[m+1], Tuple(K))
        all(iszero, k) && continue
        phase(J) = cispi(sum(Tuple(J) .* Tuple(K)) / 2)
        mode = sum(rho[J+oneunit(J)] * conj(phase(J)) for J in nodes) / 64
        for J in nodes, d = 1:3
            E[J+oneunit(J), d] += k[d] * imag(mode * phase(J)) / sum(abs2, k)
        end
    end
    return rho, E
end

function _clt_verlet!(x, v, q, h)
    function half_kick!()
        _, E = _clt_field(x, q)
        for p in eachindex(x, v, q)
            corners = _clt_corners(x[p])
            force = ntuple(d -> sum(weight * E[I, d] for (I, weight) in corners), 3)
            v[p] = v[p] .+ (h / 2 * q[p]) .* force
        end
    end
    half_kick!()
    map!((a, b) -> mod.(a .+ h .* b, 1), x, x, v)
    half_kick!()
    return nothing
end

# A twice-initialized source has collision epoch 1, unlike a new destination.
Base.@nospecializeinfer function _clt_seeded(
    @nospecialize(build),
    @nospecialize(advance!),
    @nospecialize(transfer!),
    @nospecialize(arrays),
    @nospecialize(fixture),
    @nospecialize(empty),
    comm,
)
    first_grid, second_grid = _clt_grids(comm)
    bits(st, species) = _clt_bits(arrays(st.inner), species, comm)
    source_species, species = fixture(comm), empty()
    source, model = build(first_grid, source_species), build(second_grid, species)
    init!(source, source_species)
    init!(source, source_species)
    advance!(source, source_species)
    expected = bits(source, source_species)
    @test count(==(1), expected[2][9, :, :]) == sum(expected[2][9, :, :]) == 128

    @test transfer!(model, source) === model
    @test bits(model, species) == bits(source, source_species) == expected
    @test model.phase === :ready && model.collision_epoch == source.collision_epoch == 1
    @test model.source_count == 1 && model.source_time == 1 / 32
    @test model.inner.time[] == source.inner.time[] && model.inner.step[] == source.inner.step[]

    rank = MPI.Comm_rank(comm)
    directory = MPI.bcast(rank == 0 ? mktempdir() : "", 0, comm)
    try
        save_mpi_checkpoint(directory, source)
        # Scattering uses the epoch, step and cell, so a lost key would change velocities.
        advance!(source, source_species)
        advance!(model, species)
        @test model.source_count == source.source_count == 2
        continued = bits(model, species)
        @test _clt_close(continued, bits(source, source_species))

        # The files restore the same state on the new layout, over the later one.
        @test_throws ArgumentError load_mpi_checkpoint!(model, directory)
        @test bits(model, species) == continued
        @test load_mpi_checkpoint!(model, directory; repartition = true) === model
        @test bits(model, species) == expected
        @test model.collision_epoch == 1 && model.source_count == 1
        advance!(model, species)
        @test _clt_close(bits(model, species), bits(source, source_species))
    finally
        MPI.Barrier(comm)
        rank == 0 && rm(directory; recursive = true)
    end
    return source, model
end

@testset "Live collisional transfer between process grids" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    policy = :sha256_destination_rank_reseed_v1
    h = 1 / 32
    coulomb = (dt = h, coulomb_log = 1.0, epsilon0 = 1.0, weight_to_number = 1.0)
    advance!(st, species) = step!(st, species, h)
    electrostatic(model) = (model.E..., model.rho)
    function electrostatic_model(grid, species; stream...)
        inner = distributed_electrostatic_pic(grid, species; grid_dc = :project)
        return distributed_collisional_electrostatic_pic(inner, species; coulomb..., stream...)
    end
    electromagnetic(m) = (m.E..., m.B..., m.J..., m.rho_n, m.rho_np1)
    function electromagnetic_model(grid, species; n_sub = 1, stream...)
        inner = distributed_empic(grid, species; c = 1.0, grid_dc = :project, n_sub)
        _pencil_fill_mode!(inner.B[3], i -> 1 / 8 + sinpi(i[1] / 2) / 64)
        return distributed_collisional_empic(inner, species; coulomb..., stream...)
    end

    @testset "Seeded electrostatic" begin
        source, model = _clt_seeded(
            (grid, species) -> electrostatic_model(grid, species; collision_seed = 0x71),
            advance!,
            repartition_espic!,
            electrostatic,
            _crs_species,
            _crs_empty,
            comm,
        )
        # Cell-keyed streams have no rank stream to redistribute.
        @test_throws ArgumentError repartition_espic!(model, source; rng_redistribution = policy)
    end
    @testset "Seeded electrostatic with collision half steps" begin
        stream = (collision_seed = 0x71, split_policy = :coulomb_verlet_coulomb)
        source, model = _clt_seeded(
            (grid, species) -> electrostatic_model(grid, species; stream...),
            advance!,
            repartition_espic!,
            electrostatic,
            _crs_species,
            _crs_empty,
            comm,
        )
        # Equal weights and masses: each half step conserves energy and momentum.
        for st in (source, model), half in (:opening_collision, :closing_collision)
            change = getproperty(st.last_work.work, half)
            @test abs(change.energy) <= 64eps() && all(p -> abs(p) <= 64eps(), change.momentum)
        end
    end
    @testset "Zero logarithms leave velocity Verlet with variable intervals" begin
        species, whole = _crs_species(comm), _crs_species(MPI.COMM_SELF)
        # These speeds carry particles into other cells and around the box.
        foreach(ps -> foreach(a -> a .*= 6, ps.v), (species..., whole...))
        vectors(name) =
            [ntuple(d -> getproperty(ps, name)[d][p], 3) for ps in whole for p = 1:64]
        x, v, q = vectors(:x), vectors(:v), [ps.q for ps in whole for _ = 1:64]
        split = (split_policy = :coulomb_verlet_coulomb, step_policy = :variable)
        grid = first(_clt_grids(comm))
        st = electrostatic_model(grid, species; collision_seed = 0x71, split..., coulomb_log = 0.0)
        init!(st, species)
        bits() = _clt_bits(electrostatic(st.inner), species, comm)
        for interval in (h, 0.0, h / 2)
            before = bits()
            step!(st, species, interval)
            fields, particles = bits()
            if iszero(interval)
                @test (fields, particles) == before
            else
                _clt_verlet!(x, v, q, interval)
            end
            expected = [(d <= 3 ? x : v)[p+64*(s-1)][mod1(d, 3)] for d = 1:6, p = 1:64, s = 1:2]
            rho, E = _clt_field(x, q)
            @test maximum(abs, E) > 1e-2
            moved = reinterpret(Float64, particles[1:6, 1:64, :])
            @test maximum(abs, moved .- expected) <= 512eps()
            @test maximum(abs, reinterpret(Float64, fields) .- cat(E, rho; dims = 4)) <= 512eps()
        end
        report = electrostatic_diagnostics(st, species)
        @test report.time == report.exact_source_time == 3 // 64 && report.step == 2
        @test report.collision_last_duration == h / 2
        work = report.last_work.work
        @test all(c -> iszero(c.energy), (work.opening_collision, work.closing_collision))
    end
    @testset "Seeded electromagnetic $split_policy, $n_sub substeps" for (split_policy, n_sub) in (
        (:field_then_coulomb, 1),
        (:field_then_coulomb, 2),
        (:coulomb_field_coulomb, 1),
    )
        collision_stream = :philox4x32_10_cell_channel_counter_v1
        options = (; collision_seed = 0x71, collision_stream, split_policy, n_sub)
        _clt_seeded(
            (grid, species) -> electromagnetic_model(grid, species; options...),
            advance!,
            repartition_empic!,
            electromagnetic,
            _crs_species,
            _crs_empty,
            comm,
        )
    end
    @testset "Seeded hybrid with evolving pressure" begin
        physics = HybridModel(EvolvingElectrons{Float64}(5 / 3); nfloor = 1 / 16)
        _clt_seeded(
            (grid, species) -> _chy_model(grid, physics, species, 2.0),
            (st, species) -> step!(st, species, h; NB = 2),
            repartition_hybrid!,
            model -> _chy_fields(model.fields),
            _chy_species,
            () -> [ParticleSet{3,Float64}(0; q = 1, m = 1)],
            comm,
        )
    end
    @testset "Rank streams of the $name model" for (name, build, transfer!, arrays) in (
        ("electrostatic", electrostatic_model, repartition_espic!, electrostatic),
        ("electromagnetic", electromagnetic_model, repartition_empic!, electromagnetic),
    )
        first_grid, second_grid = _clt_grids(comm)
        same_grid, _ = _clt_grids(comm)
        xoshiro = HybridPlasmaPIC.Random.Xoshiro
        bits(st, species) = _clt_bits(arrays(st.inner), species, comm)
        source_species, same_species, species = _crs_species(comm), _crs_empty(), _crs_empty()
        source = build(first_grid, source_species; rng = xoshiro(100 + rank))
        same = build(same_grid, same_species; rng = xoshiro(200 + rank))
        model = build(second_grid, species; rng = xoshiro(300 + rank))
        init!(source, source_species)
        advance!(source, source_species)
        expected = bits(source, source_species)

        # The same ownership keeps each rank's stream.
        @test transfer!(same, source) === same
        @test same.rng == source.rng && same.rng !== source.rng
        @test bits(same, same_species) == expected

        # A changed layout needs the declared reseed and leaves the model alone
        # without it. The reseed repeats and differs between ranks.
        @test_throws ArgumentError transfer!(model, source)
        @test model.phase === :uninitialized && model.rng == xoshiro(300 + rank)
        @test all(ps -> isempty(ps.weight), species)
        @test transfer!(model, source; rng_redistribution = policy) === model
        @test bits(model, species) == expected
        stream = copy(model.rng)
        draws = _crs_first_draws(model, comm)
        @test allunique(draws) && isdisjoint(draws, _crs_first_draws(source, comm))
        @test transfer!(model, source; rng_redistribution = policy) === model
        @test model.rng == stream

        for (st, owned) in ((source, source_species), (same, same_species), (model, species))
            advance!(st, owned)
        end
        reference, reseeded = bits(source, source_species), bits(model, species)
        @test same.rng == source.rng && _clt_close(bits(same, same_species), reference)
        # New draws scatter the same particles differently.
        @test reseeded[2][7:9, :, :] == reference[2][7:9, :, :]
        @test _clt_difference(reseeded[2][4:6, :, :], reference[2][4:6, :, :]) > 1e-6
    end
end
