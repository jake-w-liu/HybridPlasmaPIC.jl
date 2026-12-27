# Direct coefficient comparison and independent high precision reference.
using HybridPlasmaPIC, Test, Statistics, Random
import CUDA
const E = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
println((; Julia = VERSION, cpu = Sys.CPU_NAME, cuda = pkgversion(CUDA)))
@assert Threads.nthreads() == 1
function configuration(n, dx, c, dt, species)
    parts = E._ciy_coefficients(dt, dx, c, species)
    return (; n, dx, c, species, variable_dt = true, parts...), E._ciy_courant(n, dx, dt, c)
end
function reference(cfg, h)
    dx = BigFloat(cfg.dx)
    c = BigFloat(cfg.c)
    H = BigFloat(h)
    return (;
        dt = h,
        magnetic = Float64(H / dx),
        electric = Float64(H * c^2 / dx),
        kicks = map(((q, m),) -> Float64(H * q / m), cfg.species),
        courant = Float64(H * c / dx),
    )
end
@testset "Compare binary and nonbinary changes with 256-bit coefficients" begin
    rng = Xoshiro(518)
    for _ = 1:120
        pop = ntuple(i -> ((isodd(i) ? 1 : -1) * (0.5 + rand(rng)), 0.5 + rand(rng)), 4)
        cfg, base =
            configuration(rand(rng, 6:200), 0.5 + rand(rng), 0.5 + rand(rng), 0.5 + rand(rng), pop)
        for shift in (-950, -7, -1, 0, 2, 8, 480)
            h = ldexp(cfg.dt, shift)
            @test E._ciy_scaled_factors(cfg, h, base) === reference(cfg, h)
            @test E._ciy_factors(cfg, h, base) === E._ciy_factors(cfg, h)
            for x in (prevfloat(h), nextfloat(h))
                @test E._ciy_scaled_factors(cfg, x, base) === nothing
                @test E._ciy_factors(cfg, x, base) === reference(cfg, x)
            end
        end
    end
end
original(c, h, b) = E._ciy_factors(c, h)
scaled(c, h, b) = E._ciy_factors(c, h, b)
function batch(f, c, hs, b)
    sum = 0.0
    for h in hs
        factors = f(c, h, b)
        sum += factors.magnetic + factors.electric + factors.courant + last(factors.kicks)
    end
    return sum
end
function cost(cfg, b, mode, hs)
    @test batch(original, cfg, hs, b) === batch(scaled, cfg, hs, b)
    GC.gc()
    times = [Float64[], Float64[]]
    sizes = [Int[], Int[]]
    for trial = 1:11
        for i in (isodd(trial) ? (1, 2) : (2, 1))
            measurement = @timed batch(i == 1 ? original : scaled, cfg, hs, b)
            push!(times[i], 1e9 * measurement.time / length(hs))
            push!(sizes[i], measurement.bytes)
        end
    end
    println((;
        species = length(cfg.species),
        mode,
        steps = length(hs),
        ns = map(median, times),
        bytes = map(x -> median(x) / length(hs), sizes),
        times,
        sizes,
    ))
end
for species in (((-1.0, 1.0),), ((-2.0, 1.5), (1.0, 0.75), (0.0, 2.0), (-1.0, 3.0)))
    c, b = configuration(16, 1.0, 1.25, 1 / 8, species)
    for (mode, h) in ((:original, c.dt), (:dyadic, c.dt / 2), (:nonbinary, 3c.dt / 2))
        cost(c, b, mode, fill(h, 1024))
    end
end
