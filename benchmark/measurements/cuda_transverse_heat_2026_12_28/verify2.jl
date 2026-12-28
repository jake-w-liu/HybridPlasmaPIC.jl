@testset "physical audit" begin
    for T in (Float32, Float64)
        @testset "null direction, both signs $T" begin
            for mode in (:harmonic, :spitzer), sign in (1, -1)
                st = init!(cold(T, mode; sign))
                before = cuda_hybrid_host_snapshot(st)
                @test_throws "nonzero magnetic direction" step!(st)
                @test isequal(before, cuda_hybrid_host_snapshot(st))
                for old in ("base641", "base6"),
                    (read!, suffix) in ((load_checkpoint!, "raw"), (load_archive!, "arch"))

                    @test_throws "nonzero magnetic direction" read!(st, "$(old)_$mode$T.$suffix")
                    @test isequal(before, cuda_hybrid_host_snapshot(st))
                end
                @test step!(st; dt = T(1 / 8)) === st
                s = cuda_hybrid_host_snapshot(st)
                @test all(iszero, s.fields.pe)
                path = "tmp/testcold"
                for (write!, read!) in (
                    (save_checkpoint, load_checkpoint!),
                    ((path, st) -> archive_run(path, st; rng_seed = 0), load_archive!),
                )
                    write!(path, st)
                    fresh = cold(T, mode; count = 1)
                    read!(fresh, path)
                    @test isequal(s, cuda_hybrid_host_snapshot(fresh))
                    @test step!(fresh; dt = T(1 / 16)) === fresh
                end
                equal = init!(cold(T, mode; sign, equal = true))
                @test step!(equal) === equal
                @test all(iszero, cuda_hybrid_host_snapshot(equal).fields.pe)
            end
        end
        flush(stdout)
        @testset "transverse flux, full coupled and historical continuation $T" begin
            stationary = init!(face(T))
            s0 = cuda_hybrid_host_snapshot(stationary)
            if T === Float32
                @test_throws "per-particle Euler certificate" step!(stationary)
                @test isequal(s0, cuda_hybrid_host_snapshot(stationary))
            else
                @test step!(stationary) === stationary
            end
            for axis = 1:3
                st = init!(face(T; axis, flow = true))
                before = cuda_hybrid_host_snapshot(st)
                @test before.policy === 3
                rate = heating(st)
                target = -ldexp(T(4), -120)
                @show T axis target rate[1] rate[1] / target sum(Float64, rate)
                @test rate[1] ≈ target rtol = 8eps(T) atol = 0
                @test iszero(sum(Float64, rate))
                @test step!(st) === st
                s = cuda_hybrid_host_snapshot(st)
                @test s.policy === 3 && s.step === 1
                @test minimum(s.fields.pe) > 0 && all(isfinite, s.fields.pe)
                @test s.fields.pe != before.fields.pe
                path = "tmp/face"
                for (write!, read!, suffix) in (
                    (save_checkpoint, load_checkpoint!, "raw"),
                    ((path, st) -> archive_run(path, st; rng_seed = 0), load_archive!, "arch"),
                )
                    write!(path, st)
                    fresh = face(T; axis, flow = true, count = 1)
                    read!(fresh, path)
                    @test isequal(s, cuda_hybrid_host_snapshot(fresh))
                    advanced = cuda_hybrid_host_snapshot(step!(fresh; dt = T(1 / 128)))
                    @test advanced.step == 2 && advanced.policy === 3
                    oldname = "base6_flow$axis$T"
                    old = deserialize("$oldname.raw")
                    read!(fresh, "$oldname.$suffix")
                    restored = cuda_hybrid_host_snapshot(fresh)
                    @test isequal(restored, (; old..., runtime = restored.runtime))
                    @test restored.policy === (T === Float32 ? 1 : 2)
                    @test step!(fresh; dt = zero(T)) === fresh
                    @test_throws ArgumentError step!(fresh; dt = T(1))
                    @test isequal(restored, cuda_hybrid_host_snapshot(fresh))
                    write!(path, fresh)
                    resumed = face(T; axis, flow = true, count = 2)
                    read!(resumed, path)
                    @test isequal(restored, cuda_hybrid_host_snapshot(resumed))
                    @test cuda_hybrid_host_snapshot(step!(resumed; dt = T(1 / 128))).policy === 3
                    serialize(path, (; restored..., policy = 4))
                    @test_throws ArgumentError load_checkpoint!(fresh, path)
                    @test isequal(restored, cuda_hybrid_host_snapshot(fresh))
                    @test cuda_hybrid_host_snapshot(init!(fresh)).policy === 3
                end
            end
        end
        flush(stdout)
        T === Float64 && profile(() -> face(T), "face$T")
        profile(() -> face(T; flow = true), "flow$T")
        profile(() -> cold(T, :spitzer), "cold$T")
    end
end
flush(stdout)
