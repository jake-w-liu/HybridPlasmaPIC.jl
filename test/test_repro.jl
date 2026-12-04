using HybridPlasmaPIC, Test
using Random
using Serialization

# Build a small but real 1D3V hybrid run: grid, model, stepper, particles.
function _build_run(; N = 64, n = (16,), L = (4.0,), seed = 2026)
    g = FourierGrid(n, L)
    model = HybridModel(IsothermalElectrons(1.0); η = 0.0, nfloor = 1e-6)
    st = HybridStepper(g, model, CIC(), N)
    ps = ParticleSet{1,Float64}(N; q = 1.0, m = 1.0)
    rng = MersenneTwister(seed)
    load_lattice_1d!(ps, 0.0, L[1])
    load_maxwellian!(ps, rng, (0.5, 0.0, 0.0), (0.1, 0.1, 0.1))
    set_density_weight!(ps, 1.0, g)
    # A nonzero guide field so B and E are nontrivial.
    fill!(st.fields.B[3], 0.7)
    init!(st, ps)
    return g, model, st, ps
end

@testset "operators_match (Phase-1 migration check)" begin
    for (n, L) in (((16,), (3.0,)), ((8, 8), (2.0, 3.0)), ((4, 5, 6), (1.0, 2.0, 3.0)))
        @test operators_match(FourierGrid(n, L)) === true
    end
    # Independently confirm the two derivative implementations agree to ~1e-14.
    g = FourierGrid((24,), (5.0,))
    f = rand(MersenneTwister(7), Float64, 24)
    a = HybridPlasmaPIC.deriv(f, g, 1)
    b = SpectralOperators.deriv!(similar(f), f, FourierGrid((24,), (5.0,)), 1)
    @test maximum(abs.(a .- b)) <= 1e-14
end

@testset "sample_particles (sampled dumps, §6)" begin
    _, _, _, ps = _build_run(; N = 100)
    s = sample_particles(ps, 10)
    # cld(100,10) = 10 entries: indices 1,11,21,...,91, copied from the source.
    @test s.index == collect(1:10:100)
    @test length(s.x[1]) == 10 && all(length(v) == 10 for v in s.v)
    @test s.x[1] == ps.x[1][s.index]
    @test s.v[2] == ps.v[2][s.index]
    s.x[1][1] = -999.0
    @test ps.x[1][1] != -999.0
    # Non-divisor count, stride 1 returns all, stride 0 rejected.
    _, _, _, ps2 = _build_run(; N = 64)
    @test length(sample_particles(ps2, 10).index) == cld(64, 10)
    @test length(sample_particles(ps2, 1).index) == 64
    @test_throws ArgumentError sample_particles(ps2, 0)
end

@testset "archive_run / load_archive round-trip and validation" begin
    g, model, st, ps = _build_run()
    step!(st, ps, 0.05)
    step!(st, ps, 0.05)
    layout = "mpi;ranks=2;dims=(2);coords=(1);periodic=(true)"
    mktempdir() do dir
        checkpoint_path = joinpath(dir, "checkpoint.bin")
        path = joinpath(dir, "archive.bin")
        save_checkpoint(checkpoint_path, st, ps)
        ret = archive_run(
            path,
            st,
            ps;
            rng_seed = 31415,
            filter_desc = "exp_filter(36,8)",
            diagnostic_desc = "energy",
            rank_layout = layout,
        )
        @test ret == path
        a = load_archive(path)
        @test a.meta isa RunMetadata
        @test a.meta.rng_seed == 31415
        @test a.meta.normalization == "Omega_ci"
        @test a.meta.boundary_desc == "periodic"
        @test a.meta.filter_desc == "exp_filter(36,8)"
        @test a.meta.diagnostic_desc == "energy"
        @test a.meta.rank_layout == layout
        # The archive holds the validated checkpoint state of the live run.
        @test a.state == deserialize(checkpoint_path)
        @test a.state.D == 1 && a.state.ncell == g.n && a.state.L == g.L
        @test a.state.model === st.model && a.state.shape === st.shape
        @test a.state.step == st.step[] && a.state.time == st.time[]
        @test a.state.last_dt == st.last_dt[]
        @test a.state.q == ps.q && a.state.m == ps.m
        @test a.state.x == ps.x && a.state.v == ps.v && a.state.weight == ps.weight
        @test a.state.id == ps.id && a.state.tag == ps.tag
        @test a.state.B == st.fields.B && a.state.E == st.fields.E
        @test_throws ArgumentError archive_run(path, st, ps; rng_seed = big(typemax(Int)) + 1)
        # Validation happens before writing, preserving the prior valid archive.
        resize!(ps.v[3], length(ps.v[3]) - 1)
        @test_throws ArgumentError archive_run(path, st, ps; rng_seed = 7)
        @test load_archive(path).state == a.state
    end
end

@testset "CAM-CL archive preserves the restart state" begin
    g, model, initial, ps = _build_run(; N = 32)
    st = CAMCLStepper(g, model, CIC(), nparticles(ps))
    for c = 1:3
        st.fields.B[c] .= initial.fields.B[c]
    end
    init_camcl!(st, ps)
    step_camcl!(st, ps, 0.01)
    mktempdir() do dir
        checkpoint_path = joinpath(dir, "checkpoint.bin")
        archive_path = joinpath(dir, "archive.bin")
        save_checkpoint(checkpoint_path, st, ps)
        archive_run(archive_path, st, ps; rng_seed = 7)
        state = load_archive(archive_path).state
        @test deserialize(checkpoint_path) == state
        @test state.integrator === :camcl
        @test state.cl_live == st.cl_live[]
        @test state.cl_h == st.cl_h[]
    end
end

@testset "electrostatic archives preserve canonical restart state" begin
    # One archive per electrostatic state type; the writer is generic in T and D.
    T = Float64
    for (State, D) in ((Electrostatic1D, 1), (ElectrostaticPIC, 2))
        g = FourierGrid(ntuple(_ -> 4, D), ntuple(_ -> T(2π), D))
        counts = ntuple(_ -> 8, D)
        ps = ParticleSet{D,T}(prod(counts); q = -one(T))
        load_lattice!(ps, ntuple(_ -> zero(T), D), g.L, counts)
        set_density_weight!(ps, one(T), g)
        ps.v[1] .= T(0.01) .* sin.(ps.x[1])
        st = State(g, nparticles(ps))
        init_espic!(st, ps)
        step_espic!(st, ps, T(0.02))
        mktempdir() do dir
            checkpoint_path = joinpath(dir, "checkpoint.bin")
            archive_path = joinpath(dir, "archive.bin")
            save_checkpoint(checkpoint_path, st, ps)
            archive_run(archive_path, st, ps; rng_seed = 11)
            archived = load_archive(archive_path)
            @test archived.state == deserialize(checkpoint_path)
            @test archived.meta.rng_seed == 11
            @test archived.state.primed
            @test archived.state.last_dt == T(0.02)
            ps.m = T(2)
            @test_throws ArgumentError archive_run(archive_path, st, ps; rng_seed = 11)
            @test load_archive(archive_path).state == archived.state
        end
    end
end

@testset "archive corruption detected (checksum via load_run)" begin
    _, _, st, ps = _build_run(; N = 32)
    mktemp() do path, io
        close(io)
        archive_run(path, st, ps; rng_seed = 1)
        # load_archive must reject a tampered checksum (it delegates to load_run).
        cont = deserialize(path)
        bad = (
            schema = cont.schema,
            meta = cont.meta,
            state = cont.state,
            checksum = cont.checksum == repeat("0", 64) ? repeat("1", 64) : repeat("0", 64),
        )
        serialize(path, bad)
        @test_throws ErrorException load_archive(path)
    end
end
