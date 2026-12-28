using HybridPlasmaPIC, Test, Random
import CUDA
@assert VERSION >= v"1.13" && Threads.nthreads() == 1
CUDA.allowscalar(false)
const E = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
println(VERSION, " ", pkgversion(CUDA), " exact host replay")
function check_short(T, dt, hazard, rate, cap, count, rng)
    clocks = accumulate(+, fill(dt, count))
    @test H._fixed_step_replayed_time(dt, count) == clocks[end]
    runs = E._des_source_runs(dt, count)
    i = 1
    for (opened, closed, n) in runs
        @test opened == (i == 1 ? zero(T) : clocks[i-1])
        @test closed == clocks[i+n-1]
        @test all(
            k -> (Q(clocks[k]) - Q(opened)) * n == (Q(closed) - Q(opened)) * (k - i + 1),
            i:i+n-1,
        )
        i += n
    end
    @test i == count
    totals = [Int(min(cap, floor(BigInt, Q(c) * Q(rate)))) for c in clocks]
    batches = diff([0; totals])
    peak = maximum(@view batches[1:end-1])
    phase = (born = totals[end], last_born = batches[end])
    policy = (; rate, capacity = cap, birth_limit = peak)
    @test E._des_check_pair_history(policy, phase, dt, count) === nothing
    if peak > 0
        @test_throws "earlier pair batch" E._des_check_pair_history(
            (; policy..., birth_limit = peak - 1),
            phase,
            dt,
            count,
        )
    end
    records = T[]
    for k in (1, 2, 3, count ÷ 2, count - 1, count, rand(rng, 1:count))
        b = hazard * clocks[k]
        isfinite(b) && b > floatmin(T) && push!(records, prevfloat(b), b, nextfloat(b))
    end
    append!(records, T[floatmin(T), 1, 1, 2, 3, 8, floatmax(T)])
    sort!(records)
    exact_exposures = Q.(clocks[1:end-1]) .* Q(hazard)
    expected = filter(<(count), searchsortedfirst.(Ref(exact_exposures), Q.(records)))
    got = E._des_photo_steps((; hazard), records, identity, dt, count)
    @test got == expected
    peak = maximum((count_i -> Base.count(==(count_i), expected)).(unique(expected)); init = 0)
    @test E._des_check_photo_batches(got, peak) === nothing
    if peak > 0
        @test_throws "earlier photoionization" E._des_check_photo_batches(got, peak - 1)
    end
end
function check_long(T)
    n = 1 << precision(T)
    dt = inv(T(n))
    @test H._fixed_step_replayed_time(dt, n) == one(T)
    @test_throws "cannot reach" H._fixed_step_replayed_time(dt, n + 1)
    @test H._fixed_step_replayed_time(dt, n + 1, zero(T); saturate = true) == one(T)
    records = T[dt, 2dt, prevfloat(T(0.5)), T(0.5), nextfloat(T(0.5)), prevfloat(one(T)), one(T)]
    expected = filter(<(n), ceil.(Int, Q.(records) .* n))
    @test E._des_photo_steps((hazard = one(T),), records, identity, dt, n) == expected
    @test E._des_photo_steps((hazard = zero(T),), records, identity, dt, n) == Int64[]
    @test sum(last, E._des_source_runs(dt, n)) == n - 1
    @test length(E._des_source_runs(dt, n)) < 4precision(T)
    @test_throws "earlier pair batch" E._des_check_pair_history(
        (rate = T(1.125n), capacity = 127, birth_limit = 1),
        (born = 127, last_born = 0),
        dt,
        n,
    )
    @test E._des_check_pair_history(
        (rate = T(1.125n), capacity = 127, birth_limit = 2),
        (born = 127, last_born = 0),
        dt,
        n,
    ) === nothing
    @test E._des_check_pair_history(
        (rate = T(1.125n), capacity = 8, birth_limit = 1),
        (born = 8, last_born = 0),
        dt,
        n,
    ) === nothing
    # A nonbinary single-precision clock can last many millions of steps. Compare each run's last two endpoints directly.
    if T === Float32
        dt = T(0.1)
        n = 18_000_000
        runs = E._des_source_runs(dt, n + 1)
        t = zero(T)
        for (opened, closed, k) in runs
            @test t == opened
            for i = 1:k
                t += dt
            end
            @test t == closed
        end
        @test t == H._fixed_step_replayed_time(dt, n)
    end
end
@testset "independent exact host clocks" begin
    rng = MersenneTwister(281143)
    for T in (Float32, Float64)
        check_long(T)
        hi = exponent(floatmax(T)) - 12
        for j = 1:72
            e = j <= 2 ? (-1)^j * hi : rand(rng, -hi:hi)
            h = ldexp(T(0.5) + rand(rng, T), e)
            rate = j % 7 == 0 ? floatmax(T) : ldexp(T(1) + 3rand(rng, T), -e)
            hazard =
                j % 8 == 0 ? floatmax(T) : j % 9 == 0 ? zero(T) : ldexp(T(0.375) + rand(rng, T), -e)
            check_short(T, h, hazard, rate, rand(rng, 0:800), rand(rng, 3:256), rng)
        end
    end
end
@show Sys.maxrss()
