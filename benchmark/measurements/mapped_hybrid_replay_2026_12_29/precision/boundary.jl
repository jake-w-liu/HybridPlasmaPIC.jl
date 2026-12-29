@testset "Independent P19 phase and clock oracles" begin
    for T in (Float32, Float64)
        u = ldexp(one(T), precision(T))
        for speed in (-u, u), tracer in (false, true)
            r = drift(T, speed; tracer)
            @test r.motion == r.ddensity == 0
        end
        @test all(isone, divergence(T).ratio)
        for v in (false, true)
            st = forcefree(T, -u; tracer = v)
            step!(st, st.owners, one(T))
            seed = H._checkpoint_state(st, st.owners)
            raw = joinpath(pwd(), "wind-$T-$v.raw")
            archive = raw * ".archive"
            save_checkpoint(raw, st)
            archive_run(archive, st; rng_seed = 0)
            target = forcefree(T, -u; tracer = v)
            load_checkpoint!(target, raw)
            @test isequal(seed, H._checkpoint_state(target, target.owners))
            load_archive!(target, archive)
            step!(target, target.owners, one(T))
            step!(st, st.owners, one(T))
            @test isequal(
                H._checkpoint_state(st, st.owners),
                H._checkpoint_state(target, target.owners),
            )
        end
        q = nextfloat(zero(T))
        mat = cold_wall(T)
        bare = cold_wall(T, :reject)
        for k = 2:5, ticks = 2:17, dt = 2:2:ticks
            reference = (iseven(ticks) && ticks - dt >= 2(k - 1))
            @test H._tah_clock_interval(mat, ticks * q, k, dt * q) == reference
            @test H._tah_clock_interval(bare, ticks * q, k, dt * q) == (ticks - dt >= k - 1)
        end
        for h in (2q, 4q, 2floatmin(T), 4floatmin(T), T(1) / T(16), T(0.003))
            step!(mat, mat.owners, h)
        end
        raw = joinpath(pwd(), "clock-$T.raw")
        archive = raw * ".archive"
        save_checkpoint(raw, mat)
        archive_run(archive, mat; rng_seed = 0)
        other = cold_wall(T)
        load_checkpoint!(other, raw)
        @test isequal(H._checkpoint_state(other), H._checkpoint_state(mat))
        load_archive!(other, archive)
        step!(other, other.owners, T(0.125))
        step!(mat, mat.owners, T(0.125))
        @test isequal(H._checkpoint_state(other), H._checkpoint_state(mat))
        fresh = cold_wall(T)
        for _ = 1:2
            step!(fresh, fresh.owners, 2q)
        end
        start = H._checkpoint_state(fresh)
        broken = alter_time(start, 3q)
        raw = raw * ".damaged"
        archive = archive * ".damaged"
        serialize(raw, broken)
        @test_throws "cannot advance" load_checkpoint!(fresh, raw)
        @test isequal(start, H._checkpoint_state(fresh))
        H.save_run(archive, broken, H.capture_metadata(; rng_seed = 0))
        @test_throws "cannot advance" load_archive!(fresh, archive)
        @test isequal(start, H._checkpoint_state(fresh))
    end
end
