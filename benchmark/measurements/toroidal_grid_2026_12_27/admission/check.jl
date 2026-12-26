# Independent Cartesian wall oracle and isolated range-recovery costs.
using HybridPlasmaPIC, Random, Test

function within(g, x, h, velocities)
    a, b, c = BigFloat.(x)
    r = hypot(hypot(a, b) - g.R0, c)
    speed = maximum(v -> sqrt(sum(component -> BigFloat(component)^2, v)), velocities)
    return r + h * speed < 1
end

function check_shell(T)
    rng = Xoshiro(70231)
    g = ToroidalGrid(4, 1, 4, 8, 8; T)
    counts = zeros(Int, 2, 2)
    for _ = 1:1024
        θ, φ = T(2π) .* (rand(rng, T), rand(rng, T))
        v = ntuple(_ -> ntuple(_ -> randn(rng, T), 3), 4)
        h = T(0.125) / maximum(u -> hypot(u...), v)
        for (case, dt) in enumerate((zero(T), h))
            r = iszero(dt) ? one(T) : T(0.875)
            point = to_cartesian(g, nextfloat(r, rand(rng, -3:3)), θ, φ)
            expected = within(g, point, dt, v)
            counts[case, 1+expected] += 1
            observed =
                iszero(dt) ? HybridPlasmaPIC._tg_inside(g, point) :
                HybridPlasmaPIC._tg_inside(g, point, dt, v)
            @test observed == expected
        end
    end
    @test all(>(0), counts)
    println(T, " exterior/interior counts, stationary and moving ", counts)
end

function load(n, tiny)
    g = ToroidalGrid(3.5, 1.25, n, 4n, 4n)
    p = ParticleSet{3,Float64}(prod(gridsize(g)); q = 1.7, m = 0.94)
    volume = toroidal_metrics(g).volume
    for (b, cell) in enumerate(CartesianIndices(gridsize(g)))
        i, j, k = Tuple(cell)
        point = to_cartesian(g, g.r[i], g.θ[j], g.φ[k])
        p.x[1][b], p.x[2][b], p.x[3][b] = point
        p.v[3][b] = 0.25 * (1 - (g.r[i] / 1.25)^2)^3
        p.weight[b] = volume[i, j] / p.q
    end
    tiny && (p.weight[1] = nextfloat(0.0))
    return ToroidalHybridPIC(g, p; background_charge_density = 1, toroidal_field = 0.8)
end

function costs(n)
    cases = (load(n, false), load(n, true))
    for trial = 0:5
        for i in (iseven(trial) ? (1, 2) : (2, 1))
            s = cases[i]
            timing = @timed step!(s, 1e-5)
            d = toroidal_hybrid_diagnostics(s)
            @test d.total_ion_charge ≈ 1.7 * sum(s.configuration.weight) rtol = 2e-12
            trial == 0 && continue
            name = i == 1 ? "regular" : "tiny"
            println(join((n, name, trial, timing.time, timing.bytes, Sys.maxrss()), '\t'))
        end
    end
end

println("Julia ", VERSION, " CPU ", Sys.CPU_NAME, " threads ", Threads.nthreads())
@testset "Cartesian shell against 256-bit norms and isolated marker" begin
    check_shell(Float32)
    check_shell(Float64)
    println("n\tcase\ttrial\tseconds\tallocated_bytes\tprocess_peak_bytes")
    costs(4)
    costs(8)
end
