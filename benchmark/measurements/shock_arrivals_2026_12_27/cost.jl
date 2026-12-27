using HybridPlasmaPIC, LinearAlgebra, Random
import HybridPlasmaPIC as H
BLAS.set_num_threads(1)
H.FFTW.set_num_threads(1)
@assert VERSION == v"1.13.5" && Threads.nthreads() == 1
function measure(advance, sh, ps, rng)
    advance(sh, ps, rng)
    once() = (@allocated advance(sh, ps, rng))
    once()
    bytes = once()
    times = Float64[]
    for rep = 1:7
        elapsed = @elapsed for k = 1:20
            advance(sh, ps, rng)
        end
        push!(times, 1e6 * elapsed / 20)
    end
    println((;
        bytes,
        times,
        med_us = sort(times)[4],
        population = length(ps.weight),
        checksum = (sum(ps.x[1]), sum(sh.Bz), rand(rng)),
    ))
end
function screen(n, mt)
    rng = mt ? MersenneTwister(4) : Xoshiro(4)
    sh = PerpShock(201, 30.0; Te = 0, η = 0.01, τ = 0, B0 = 0)
    ps = ParticleSet{1,Float64}(n)
    ps.x[1] .= range(0.5, 29.5; length = n)
    ps.v[1] .= -1
    init_shock!(sh, ps)
    inj = ShockInjector(rng; drift = 1, n0 = 0, vthi = 0, weight = 1)
    bc = LeroyBoundary(rng; V1 = 1.0, vthi = 0, V2 = 1.0, vth2 = 0, B_down = 0.0, p_up = 1.0)
    @show n mt
    measure((sh, ps, r) -> step_shock!(sh, ps, 0.001; injector = inj), sh, ps, rng)
    measure((sh, ps, r) -> step_leroy_shock!(sh, ps, 0.001; bc), sh, ps, rng)
end
for n in [128, 20000], mt in [false, true]
    screen(n, mt)
end
@show Sys.maxrss()
