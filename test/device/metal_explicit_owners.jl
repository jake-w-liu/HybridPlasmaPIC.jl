using HybridPlasmaPIC, Test
include("support/metal.jl")

function moving_state(method)
    p = resident(ions([(i, (1 / 4, 0, 0)) for i = 0:7]))
    n, L, dt = (8,), (8.0f0,), 0.125f0
    if method === :hybrid
        model = HybridModel(IsothermalElectrons(0.0f0))
        st = metal_hybrid_stepper(n, L, model, p; dt)
        return p, st, metal_hybrid_host_snapshot
    end
    st = metal_electrostatic_stepper(n, L, p; dt)
    return p, init!(st), metal_electrostatic_host_snapshot
end

@testset "Metal population identity, $method" for method in (:hybrid, :electrostatic)
    p, st, snapshot = moving_state(method)
    saved = snapshot(st)
    clone = ParticleSet{1,Float32}(p.x, p.v, p.weight, p.id, p.tag, p.q, p.m)
    @test clone !== p && only(clone.x) === only(p.x)
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 0)
        bytes = read(raw), read(arc)
        @test_throws "population" step!(st, [clone]; dt = 0)
        st.species[1] = clone
        @test_throws "population" step!(st, [p]; dt = 0)
        @test_throws "population" step!(st; dt = 0)
        @test_throws "population" step!(st)
        @test_throws "population" init!(st)
        @test_throws "population" snapshot(st)
        @test_throws "population" save_checkpoint(raw, st)
        @test_throws "population" archive_run(arc, st; rng_seed = 1)
        @test_throws "population" load_checkpoint!(st, raw)
        @test_throws "population" load_archive!(st, arc)
        @test (read(raw), read(arc)) == bytes
        st.species[1] = p
        @test isequal(snapshot(st), saved)
        for (load!, file) in ((load_checkpoint!, raw), (load_archive!, arc))
            @test load!(st, file) === st
            @test isequal(snapshot(st), saved)
            @test step!(st) === st
            @test first(Array(only(p.x))) == 1.0f0 / 32
        end
    end
end
