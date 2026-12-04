# IO-001 — checkpoint/restart. A run interrupted and restarted from a checkpoint
# must continue bitwise-identically to the uninterrupted run (stepping is
# deterministic: no RNG, serial loops). Writable-view restores and mutable
# configuration ownership are covered in test_io_particle_storage.jl and
# test_io_configuration_ownership.jl; checkpoint clocks in test_io_clock.jl.

using HybridPlasmaPIC, Test, Random, Serialization

struct CheckpointArrayElectrons <: HybridPlasmaPIC.ElectronClosure
    temperature::Vector{Float64}
    alias::Vector{Float64}
end

function HybridPlasmaPIC.electron_pressure!(pe, n, c::CheckpointArrayElectrons)
    @. pe = c.temperature[1] * n
    return pe
end

function build_camcl_checkpoint_run(::Type{T}, ::Val{D}) where {T,D}
    n = ntuple(d -> d == 1 ? 8 : 4, D)
    L = ntuple(_ -> T(2π), D)
    counts = ntuple(d -> 2n[d], D)
    g = FourierGrid(n, L)
    ps = ParticleSet{D,T}(prod(counts))
    load_lattice!(ps, ntuple(_ -> zero(T), D), L, counts)
    set_density_weight!(ps, one(T), g)
    ps.v[1] .= T(0.03) .* sin.(ps.x[1])
    ps.v[2] .= T(0.01) .* cos.(ps.x[1])
    st = CAMCLStepper(g, HybridModel(IsothermalElectrons(T(0.1))), CIC(), nparticles(ps))
    fill!(st.fields.B[1], one(T))
    for I in CartesianIndices(n)
        x = T(I[1] - 1) * g.dx[1]
        st.fields.B[2][I] = T(0.05) * sin(x)
        st.fields.B[3][I] = T(0.02) * cos(x)
    end
    init_camcl!(st, ps)
    return ps, st
end

@testset "CAM-CL checkpoint preserves persistent field and particle phases" begin
    T = Float64
    for D in (1, 3), scenario in (:initial, :live, :reset, :edited, :inactive)
        ps, st = build_camcl_checkpoint_run(T, Val(D))
        dt = T(0.02)
        if scenario != :initial
            for _ = 1:3
                step_camcl!(st, ps, dt; NB = 2)
            end
            @test st.cl_live[]
        end
        if scenario == :reset
            init_camcl!(st, ps)
            @test st.cl_h[] > zero(T)
        elseif scenario == :edited
            st.fields.B[2][1] += T(0.001)
            @test st.fields.B[2] != st.Bout[2]
        elseif scenario == :inactive
            st.cl_live[] = false
        end
        mktemp() do path, io
            close(io)
            @test save_checkpoint(path, st, ps) == path
            restored = CAMCLStepper(FourierGrid(st.g.n, st.g.L), st.model, st.shape, 1)
            particles = ParticleSet{D,T}(1)
            @test load_checkpoint!(restored, particles, path) === restored
            @test HybridPlasmaPIC._checkpoint_state(restored, particles) ==
                  HybridPlasmaPIC._checkpoint_state(st, ps)
            @test length(restored.work) == nparticles(ps)
            # Equal substeps first exercise pair persistence; changes afterward
            # exercise the same rebootstrap decisions as uninterrupted evolution.
            for (next_dt, NB) in ((dt, 2), (dt / 2, 2), (dt / 2, 4), (dt, 4))
                step_camcl!(st, ps, next_dt; NB)
                step_camcl!(restored, particles, next_dt; NB)
                @test HybridPlasmaPIC._checkpoint_state(restored, particles) ==
                      HybridPlasmaPIC._checkpoint_state(st, ps)
            end
        end
    end
end

@testset "CAM-CL checkpoint validates persistent state before mutation" begin
    ps, st = build_camcl_checkpoint_run(Float64, Val(1))
    step_camcl!(st, ps, 0.02; NB = 2)
    mktemp() do path, io
        close(io)
        save_checkpoint(path, st, ps)
        state = deserialize(path)
        destination = CAMCLStepper(st.g, HybridModel(IsothermalElectrons(2.0)), CIC(), 1)
        particles = ParticleSet{1,Float64}(1)
        fill!(particles.x[1], 0.75)
        before = deepcopy(HybridPlasmaPIC._checkpoint_state(destination, particles))
        malformed = (
            merge(state, (Blead = (state.Blead[1], state.Blead[2]),)),
            merge(state, (Blag = ([1.0], state.Blag[2], state.Blag[3]),)),
            merge(state, (Bout = map(x -> Float32.(x), state.Bout),)),
            merge(state, (cl_h = NaN,)),
            merge(state, (cl_h = 0.01f0,)),
            merge(state, (cl_h = 0.0, cl_live = true)),
            merge(state, (cl_live = 1,)),
            (; (k => v for (k, v) in pairs(state) if k != :cl_h)...),
        )
        for bad in malformed
            serialize(path, bad)
            @test_throws ArgumentError load_checkpoint!(destination, particles, path)
            @test HybridPlasmaPIC._checkpoint_state(destination, particles) == before
            @test length(destination.work) == 1
        end
    end
end

@testset "checkpoints reject switching the field integrator" begin
    ps, camcl = build_camcl_checkpoint_run(Float64, Val(1))
    hybrid = HybridStepper(camcl.g, camcl.model, camcl.shape, nparticles(ps))
    for (source, target) in ((camcl, hybrid), (hybrid, camcl))
        before = deepcopy(HybridPlasmaPIC._checkpoint_state(target, ps))
        mktemp() do path, io
            close(io)
            save_checkpoint(path, source, ps)
            @test_throws ArgumentError load_checkpoint!(target, ps, path)
            @test HybridPlasmaPIC._checkpoint_state(target, ps) == before
        end
    end
end

function build_run(seed)
    n = 16
    L = 2π
    g = FourierGrid((n,), (L,))
    N = 50n
    ps = ParticleSet{1,Float64}(N)
    load_lattice_1d!(ps, 0.0, L)
    set_density_weight!(ps, 1.0, g)
    load_quiet_velocities!(ps, MersenneTwister(seed), (0.0, 0.0, 0.0), (0.1, 0.1, 0.1))
    st = HybridStepper(g, HybridModel(IsothermalElectrons(0.5)), CIC(), N)
    fill!(st.fields.B[1], 1.0)
    x = [(i - 1) * g.dx[1] for i = 1:n]
    st.fields.B[2] .= 0.01 .* cos.(x)
    init!(st, ps)
    return ps, st
end

@testset "IO-001 checkpoint/restart bitwise" begin
    # The first step after restoration changes dt, so the restored last_dt sets
    # the velocity kick; restoring into a one-particle stepper also exercises
    # every particle-workspace resize.
    steps = (0.01, 0.015, 0.005, 0.012)
    psr, str = build_run(42)
    foreach(dt -> step!(str, psr, dt; NB = 2), steps)
    psa, sta = build_run(42)
    foreach(dt -> step!(sta, psa, dt; NB = 2), steps[1:2])
    N = nparticles(psa)
    mktemp() do path, io
        close(io)
        save_checkpoint(path, sta, psa)
        psb = ParticleSet{1,Float64}(1)
        stb = HybridStepper(sta.g, HybridModel(IsothermalElectrons(0.5)), CIC(), 1)
        @test load_checkpoint!(stb, psb, path) === stb
        @test stb.step[] == 2
        @test stb.last_dt[] == steps[2]
        @test nparticles(psb) == N
        @test length(stb.work) == N
        @test all(length(stb.Ep[c]) == N && length(stb.Bp[c]) == N for c = 1:3)
        @test length(stb.xmid[1]) == N
        foreach(dt -> step!(stb, psb, dt; NB = 2), steps[3:4])
        @test psb.x == psr.x
        @test psb.v == psr.v
        @test psb.id == psr.id
        @test stb.fields.B == str.fields.B
        @test stb.fields.E == str.fields.E
        @test stb.step[] == str.step[] == 4
        @test stb.last_dt[] == steps[end]
    end
end

@testset "checkpoint restores saved physics configuration" begin
    for (source_closure, target_closure) in (
        (CGLElectrons(0.1, 0.1, 1.0, 1.0), CGLElectrons(2.0, 3.0, 1.0, 1.0)),
        (CheckpointArrayElectrons([0.1], [0.1]), CheckpointArrayElectrons([2.0], [2.0])),
    )
        g = FourierGrid((8,), (1.0,))
        model = HybridModel(source_closure; η = 0.02, ηH = 0.001, nfloor = 1e-5, de2 = 0.1)
        a = HybridStepper(g, model, CIC(), 64)
        p = ParticleSet{1,Float64}(64)
        load_lattice_1d!(p, 0.0, 1.0)
        set_density_weight!(p, 1.0, g)
        p.weight .*= 1 .+ 0.1cos.(2π .* p.x[1])
        fill!(a.fields.B[1], 1.0)
        init!(a, p)
        step!(a, p, 0.005)
        mktemp() do path, io
            close(io)
            save_checkpoint(path, a, p)
            # Different closure/resistivity/inertia/floor must not survive restoration.
            b = HybridStepper(g, HybridModel(target_closure), CIC(), 1)
            q = ParticleSet{1,Float64}(1)
            load_checkpoint!(b, q, path)
            @test b.model.η == a.model.η
            @test b.model.ηH == a.model.ηH
            @test b.model.nfloor == a.model.nfloor
            @test b.model.de2 == a.model.de2
            step!(a, p, 0.005)
            step!(b, q, 0.005)
            @test p.x == q.x
            @test p.v == q.v
            @test a.fields.B == b.fields.B
            @test a.fields.E == b.fields.E
        end
    end
end

# Load `path` into a fresh one-particle destination on grid `g` and require an
# ArgumentError that leaves its particles, fields, clocks, model and shape untouched.
function io_hybrid_assert_rejects(
    path,
    g,
    particles = ParticleSet{1,Float64}(1);
    model = HybridModel(IsothermalElectrons(2.0)),
    shape = CIC(),
)
    target = HybridStepper(g, model, shape, 1)
    particles.x[1][1] = 0.75
    target.fields.B[1] .= 7.0
    before = deepcopy(HybridPlasmaPIC._checkpoint_state(target, particles))
    @test_throws ArgumentError load_checkpoint!(target, particles, path)
    @test HybridPlasmaPIC._checkpoint_state(target, particles) == before
    @test length(target.work) == 1
    return nothing
end

@testset "hybrid checkpoint rejects incompatible or malformed input before mutation" begin
    ps, st = build_run(2)
    step!(st, ps, 0.01; NB = 2)
    g = st.g
    mktemp() do path, io
        close(io)
        save_checkpoint(path, st, ps)
        saved = deserialize(path)
        io_hybrid_assert_rejects(path, g; shape = TSC())
        polytropic = HybridModel(PolytropicElectrons(0.5, 1.0, 5 / 3))
        io_hybrid_assert_rejects(path, g; model = polytropic)
        # Each fixed-size destination component is preflighted before any resize.
        for view_field in (:x, :v, :weight, :id, :tag)
            p = ParticleSet{1,Float64}(1)
            particles = ParticleSet{1,Float64}(
                view_field == :x ? map(a -> view(a, :), p.x) : p.x,
                view_field == :v ? map(a -> view(a, :), p.v) : p.v,
                view_field == :weight ? view(p.weight, :) : p.weight,
                view_field == :id ? view(p.id, :) : p.id,
                view_field == :tag ? view(p.tag, :) : p.tag,
                p.q,
                p.m,
            )
            io_hybrid_assert_rejects(path, g, particles)
        end
        malformed = (
            7,
            (; (k => v for (k, v) in pairs(saved) if k != :L)...),
            merge(saved, (x = (saved.x[1][1:1],),)),
            merge(saved, (x = (Float32.(saved.x[1]),),)),
            merge(saved, (B = (saved.B[1][1:1], saved.B[2], saved.B[3]),)),
            merge(saved, (B = (Float32.(saved.B[1]), saved.B[2], saved.B[3]),)),
            merge(saved, (q = 1,)),
            merge(saved, (step = "bad",)),
            merge(saved, (step = -1,)),
            merge(saved, (step = 0,)),
            merge(saved, (last_dt = 0.0,)),
            merge(saved, (last_dt = NaN,)),
            merge(saved, (last_dt = 0.01f0,)),
        )
        for bad in malformed
            serialize(path, bad)
            io_hybrid_assert_rejects(path, g)
        end
    end
end

@testset "load_checkpoint! rejects eltype mismatch" begin
    # Regression: only D and grid were validated; a Float64 checkpoint loaded into
    # a Float32 stepper was silently converted, breaking the bitwise guarantee.
    model = HybridModel(IsothermalElectrons(0.5))
    sta = HybridStepper(FourierGrid((16,), (1.0,)), model, CIC(), 32)
    psa = ParticleSet{1,Float64}(32)
    psa.x[1] .= 0.0
    model32 = HybridModel(IsothermalElectrons(0.5f0))
    stb = HybridStepper(FourierGrid((16,), (1.0f0,)), model32, CIC(), 32)
    psb = ParticleSet{1,Float32}(32)
    mktemp() do path, io
        close(io)
        save_checkpoint(path, sta, psa)
        @test_throws ArgumentError load_checkpoint!(stb, psb, path)
    end
end
