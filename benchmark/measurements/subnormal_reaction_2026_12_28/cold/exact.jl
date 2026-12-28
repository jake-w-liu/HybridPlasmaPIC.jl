using Serialization
function exact_restart(T, moving)
    g = FourierGrid((2,), (one(T),))
    function beginrun()
        ps = together(g, [(T(1 / 4),)]; speed = 0, weight = 3 / 4)
        drift = (zero(T), T(moving), zero(T))
        ps[1].v[2][1] = T(3 / 8) + drift[2]
        rng = Xoshiro(0, 1, 0, 0)
        return started(
            g,
            ps;
            neutral_inventory = 11 / 8,
            cross_section = nextfloat(zero(T)),
            E_iz = 0,
            neutral_velocity = drift,
            rng,
        )
    end
    path = joinpath(@__DIR__, "exact-$T-$moving")
    run = beginrun()
    step!(run..., 1)
    @test run[1].last.events == 1
    save_checkpoint(path, run...)
    archive_run(path * ".archive", run...; rng_seed = 0)
    copied = deserialize(path)
    @test copied.source_policy === :cold_exact_subnormal_rate_post_drift_backprime
    step!(run..., 1 / 8)
    @test run[1].last.events == 0
    after = H._checkpoint_state(run...)
    @test after.source_policy !== copied.source_policy
    for (restore!, suffix) in ((load_checkpoint!, ""), (load_archive!, ".archive"))
        fresh = beginrun()
        restore!(fresh..., path * suffix)
        @test same(copied, H._checkpoint_state(fresh...))
        step!(fresh..., 1 / 8)
        @test same(after, H._checkpoint_state(fresh...))
    end
end
@testset "Exact single-primary restart in both containers" begin
    for T in (Float32, Float64), moving in (false, true)
        exact_restart(T, moving)
    end
end
