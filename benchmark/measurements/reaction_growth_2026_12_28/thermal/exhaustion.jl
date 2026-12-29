include("startup.jl")
@testset "Thermal drift and exhausted global namespace" begin
    for T in (Float32, Float64), cells in (false, true), hit in (true, false)
        rng = Xoshiro(1)
        normals = ntuple(_ -> randn(rng, T), 3)
        drift = map(z -> -(T(1.5) * z), normals)
        target = map((u, z) -> T(Q(u) + Q(1.5) * Q(z)), drift, normals)
        squared = sum(abs2, map(Q, target))
        g = FourierGrid((2,), (one(T),))
        function fresh()
            ps = [ParticleSet{1,T}(1; q = -1, m = 1), ParticleSet{1,T}(1; q = 1, m = 3)]
            for (k, p) in enumerate(ps)
                p.id[1] = typemax(UInt64) - UInt64(3 - k)
                p.x[1][1] = T(1 / 4)
                p.weight[1] = one(T)
            end
            hit || foreach(c -> (ps[1].v[c][1] = target[c]), 1:3)
            row = (inventory = 64, velocity = drift, thermal_energy = 864)
            opt =
                cells ? (neutral_cell_baths = [row, row],) :
                (neutral_inventory = 64, neutral_velocity = drift, neutral_thermal_energy = 864)
            cfg = (
                cross_section = T(128 / sqrt(Float64(squared))),
                E_iz = T(squared / 4),
                rng = Xoshiro(1),
            )
            st = IonizingElectrostaticPIC(g, ps; opt..., cfg...)
            return init!(st, ps), ps
        end
        run = fresh()
        old = H._checkpoint_state(run...)
        @test run[1].nextid == typemax(UInt64)
        if hit
            for _ = 1:2
                @test_throws ArgumentError step!(run..., one(T))
                @test isequal(old, H._checkpoint_state(run...))
                @test !run[1].resolved_thermal_drift
            end
        else
            step!(run..., one(T))
            @test run[1].last.events == 0
            @test run[1].rng == rng
            @test run[1].nextid == typemax(UInt64)
            @test run[1].resolved_thermal_drift
            history = H._checkpoint_state(run...)
            p = joinpath(only(ARGS), "max-id.archive")
            archive_run(p, run...; rng_seed = 1)
            file = load_run(p)
            bad = merge(history, (source_policy = old.source_policy,))
            save_run(p, bad, file.meta)
            @test_throws ArgumentError load_archive!(run..., p)
            @test isequal(history, H._checkpoint_state(run...))
        end
    end
end
@show Sys.maxrss()
