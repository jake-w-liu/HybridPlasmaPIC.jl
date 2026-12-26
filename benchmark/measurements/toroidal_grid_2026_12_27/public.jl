using HybridPlasmaPIC, Test, Serialization

function runcheck(T)
    g = ToroidalGrid(3.5, 1.25, 4, 7, 9; T)
    p = ParticleSet{3,T}(1; q = 1.7, m = 0.94)
    p.x[1][1], p.x[2][1], p.x[3][1] = to_cartesian(g, 0.3, 0.7, 1.1)
    p.v[3][1] = 0.1
    make() = ToroidalHybridPIC(g, p; toroidal_field = 0.8, background_charge_density = 1.0)
    st = make()
    @inferred toroidal_metrics(g)
    @inferred toroidal_curl(g, st.state.potential)
    @inferred toroidal_hybrid_snapshot(st)
    @inferred toroidal_hybrid_diagnostics(st)
    mktempdir() do dir
        a, b = joinpath(dir, "a"), joinpath(dir, "b")
        save_checkpoint(a, st)
        archive_run(b, st)
        before = deserialize(a)
        @inferred step!(st, T(1e-4))
        after = deepcopy(st.state)
        @test before.state != after
        for (name, restore) in ((a, load_checkpoint!), (b, load_archive!))
            restore(st, name)
            @test isequal(before.state, st.state) && st.step == 0
            step!(st, 1e-4)
            @test isequal(st.state, after)
            @test_throws "missing-torus-folder" save_checkpoint(
                joinpath(dir, "missing-torus-folder", "a"),
                st,
            )
            @test isequal(st.state, after)
            @test isempty(setdiff(readdir(dir), ["a", "b"]))
        end
        st.opening.x[1] = (T(3.5), T(0), T(0))
        @test_throws ArgumentError save_checkpoint(a, st)
        @test isequal(deserialize(a), before)
    end
    step!(st, T(1e-5))
    @test st.step == 2
    @test isfinite(toroidal_hybrid_diagnostics(st).ion_power)
end
@testset "Public API, unadvanced replay, atomic publication and inference" begin
    runcheck(Float32)
    runcheck(Float64)
end
