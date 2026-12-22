# Probe of small instability runs.
using HybridPlasmaPIC, Test

@testset "Probe" begin
    for (N, nppc, nsteps, par, perp) in (
        (24, 50, 200, 3.0, 0.3), (24, 50, 200, 1.0, 0.8), (24, 50, 400, 2.0, 0.3), (24, 50, 400, 1.0, 0.8),
        (32, 20, 300, 3.0, 0.3), (32, 20, 300, 1.0, 0.8), (16, 100, 200, 3.0, 0.3), (16, 100, 200, 1.0, 0.8))
        t = @elapsed r = firehose_growth(; vth_par = par, vth_perp = perp, N, Lx = 0.2N, nppc, nsteps)
        println("PROBE firehose ", (; N, nppc, nsteps, par, perp, t), " ", r.ratio_max, " ", r.unstable_theory)
    end
    for (N, nppc, nsteps, par, perp) in (
        (24, 50, 200, 0.4, 2.0), (24, 50, 200, 0.8, 0.9), (24, 50, 400, 0.4, 1.6), (24, 50, 400, 0.8, 0.9),
        (32, 20, 300, 0.4, 2.0), (32, 20, 300, 0.8, 0.9), (16, 100, 200, 0.4, 2.0), (16, 100, 200, 0.8, 0.9))
        t = @elapsed r = ion_cyclotron_growth(; vth_par = par, vth_perp = perp, N, Lx = 0.2N, nppc, nsteps)
        println("PROBE cyclotron ", (; N, nppc, nsteps, par, perp, t), " ", r.ratio_max, " ", r.unstable_theory)
    end
    for (N, nppc, nsteps, u0, L) in (
        ((4, 16), 20, 150, 0.6, (2pi, 4pi)), ((4, 16), 20, 150, 0.0, (2pi, 4pi)),
        ((4, 24), 20, 150, 0.6, (2pi, 4pi)), ((4, 24), 20, 150, 0.0, (2pi, 4pi)),
        ((4, 16), 20, 250, 0.6, (2pi, 4pi)), ((4, 16), 20, 250, 0.0, (2pi, 4pi)))
        t = @elapsed r = weibel_growth(; u0, N, L, nppc, nsteps)
        println("PROBE weibel ", (; N, nppc, nsteps, u0, t), " ", r.wBz_max, " ", r.unstable_theory)
    end
end
