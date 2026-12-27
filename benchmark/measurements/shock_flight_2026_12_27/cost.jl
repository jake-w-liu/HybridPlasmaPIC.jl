# Run from a project developed against the source under test.
using HybridPlasmaPIC, LinearAlgebra, Random, Statistics
const H = HybridPlasmaPIC
BLAS.set_num_threads(1)
H.FFTW.set_num_threads(1)
@assert Threads.nthreads() == BLAS.get_num_threads() == H.FFTW.get_num_threads() == 1
function measure(step, sh, ps, name)
    for _ = 1:3
        step()
    end
    once() = (@allocated step())
    once()
    bytes = once()
    times = map(1:9) do repeat
        elapsed = @elapsed for i = 1:20
            step()
        end
        1e6 * elapsed / 20
    end
    println((;
        name,
        bytes,
        times,
        median_us = median(times),
        count = nparticles(ps),
        xsum = sum(ps.x[1]),
        mass = sum(sh.n),
        peak = Sys.maxrss(),
    ))
end
function trial(D, T)
    opts = (; Te = 0, η = 0, τ = 0, B0 = 0)
    sh =
        D == 1 ? PerpShock(201, T(30); opts...) :
        D == 2 ? PerpShock2D(41, 4, T(30), T(3); opts...) :
        PerpShock3D(21, 4, 3, T(30), T(3), T(3); opts...)
    ps = ParticleSet{D,T}(20_000)
    ps.x[1] .= range(T(0.5), T(29.5); length = nparticles(ps))
    ps.v[1] .= -1
    if D == 1
        init_shock!(sh, ps)
        measure(() -> step_shock!(sh, ps, 0.001), sh, ps, "wall1 $T")
        bc = LeroyBoundary(Xoshiro(8); V1 = 1, vthi = 0, V2 = 1, vth2 = 0, B_down = 0, p_up = 1)
        measure(() -> step_leroy_shock!(sh, ps, 0.001; bc), sh, ps, "fixed_offset $T")
        ps.x[1] .= range(T(0.00075), T(29.99925); length = nparticles(ps))
        init_shock!(sh, ps)
        measure(
            () -> step_leroy_shock!(sh, ps, 0.003; bc, reinjection = :remaining_drift),
            sh,
            ps,
            "remaining_drift $T",
        )
    elseif D == 2
        init_shock2d!(sh, ps)
        measure(() -> step_shock2d!(sh, ps, 0.001), sh, ps, "wall2 $T")
    else
        init_shock3d!(sh, ps)
        measure(() -> step_shock3d!(sh, ps, 0.001), sh, ps, "wall3 $T")
    end
end
println((; VERSION, cpu = Sys.CPU_NAME))
for T in (Float32, Float64), D = 1:3
    trial(D, T)
end
