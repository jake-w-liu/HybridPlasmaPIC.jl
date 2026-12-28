using HybridPlasmaPIC, Test, Random
import CUDA
const H = HybridPlasmaPIC
const E = Base.get_extension(H, :HybridPlasmaPICCUDAExt)
println("Julia ", VERSION, ", CUDA ", pkgversion(CUDA), ", host arithmetic")
@assert VERSION >= v"1.13.0"
include(joinpath(pwd(), "test/device/support/source_clock_checks.jl"))
@testset "Direct serial clock and independent batch comparisons" begin
    rng = MersenneTwister(987654)
    Q = Rational{BigInt}
    for T in (Float32, Float64)
        for i = 1:250
            dt = T(ldexp(0.5 + rand(rng), rand(rng, -90:90)))
            rate = T((rand(rng, 0:4) + rand(rng)) / dt)
            steps = rand(rng, 2:800)
            cap = rand(rng, 0:3steps)
            clock = zeros(T, steps)
            clock[1] = dt
            for j = 2:steps
                clock[j] = clock[j-1] + dt
            end
            totals = [min(cap, floor(Int, Q(rate) * Q(t))) for t in clock]
            batches = diff([0; totals])
            bound = maximum(batches[1:end-1])
            phase = (born = totals[end], last_born = batches[end])
            policy = (; rate, capacity = cap, birth_limit = bound)
            @test E._des_check_pair_history(policy, phase, dt, steps) === nothing
            if bound > 0
                strict = (; policy..., birth_limit = bound - 1)
                @test_throws "earlier pair" E._des_check_pair_history(strict, phase, dt, steps)
            end
            records = sort!([
                f(t * rate) for t in rand(rng, clock, 7) for f in (prevfloat, identity, nextfloat)
            ])
            actual = E._des_photo_steps((hazard = rate,), records, identity, dt, steps)
            openings = map(t -> Q(rate) * Q(t), clock[1:end-1])
            expected = filter(<(steps), [searchsortedfirst(openings, Q(d)) for d in records])
            @test actual == expected
        end
    end
end
println("Peak RSS ", Sys.maxrss())
