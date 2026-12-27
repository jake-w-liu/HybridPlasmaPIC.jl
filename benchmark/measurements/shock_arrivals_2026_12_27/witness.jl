using HybridPlasmaPIC, Random, LinearAlgebra
import HybridPlasmaPIC as H
BLAS.set_num_threads(1)
H.FFTW.set_num_threads(1)
@assert VERSION == v"1.13.5" && Threads.nthreads() == 1
@show VERSION
function testwall(T)
    sh = PerpShock(9, T(1); Te = 0, η = 0, τ = 0, B0 = 0)
    ps = ParticleSet{1,T}(0)
    init_shock!(sh, ps)
    injector = ShockInjector(Xoshiro(1); drift = 20, vthi = 0, weight = 0.125)
    step_shock!(sh, ps, T(1 / 8); injector)
    println((;
        T,
        N = length(ps.weight),
        xmin = minimum(ps.x[1]),
        unphysical = count(<(0), ps.x[1]),
        bounced = count(>(0), ps.v[1]),
        flux = dot(sh.s.H, sh.n),
        cursor = injector.nextid[],
    ))
end
testwall(Float64)
testwall(Float32)
function aliasing()
    bc = LeroyBoundary(
        MersenneTwister(1);
        V1 = 1,
        vthi = 0.1,
        V2 = 1,
        vth2 = 0.1,
        B_down = 1,
        p_up = 1,
    )
    rand(bc.rng)
    sh = PerpShock(length(bc.rng.vals), 1.0; Te = 0, η = 0, τ = 0, B0 = 0)
    ps = ParticleSet{1,Float64}(1)
    ps.x[1][1], ps.v[1][1] = 0.25, -4
    init_shock!(sh, ps)
    sh.wsum = bc.rng.vals
    sh.τ = NaN
    old = copy(bc.rng)
    try
        step_leroy_shock!(sh, ps, 0.125; bc)
    catch e
        println((;
            rejection = typeof(e),
            unchanged = old == bc.rng,
            expected = rand(old),
            actual = rand(bc.rng),
        ))
    end
end
aliasing()
