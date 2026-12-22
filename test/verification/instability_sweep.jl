# Probe of small instability runs.
using HybridPlasmaPIC, Test

@testset "Probe" begin
    for (N, Lx, nppc, nsteps, dt) in ((32, 12.8, 50, 600, 0.02), (32, 12.8, 50, 400, 0.04), (32, 12.8, 100, 400, 0.04), (32, 19.2, 100, 400, 0.05)), (par, perp) in ((2.0, 0.3), (1.0, 0.8))
        t = @elapsed r = firehose_growth(; vth_par = par, vth_perp = perp, N, Lx, nppc, nsteps, dt)
        println("PROBE firehose ", (; N, Lx, nppc, nsteps, dt, par, t), " ", r.ratio_max)
    end
    for (Nx, Ny, L, nppc, nsteps, dt, δ, seed) in (
        (16, 32, 12.8, 40, 300, 0.05, 0.05, 1), (16, 32, 12.8, 40, 300, 0.05, 0.2, 1), (16, 32, 12.8, 100, 300, 0.05, 0.1, 1),
        (8, 32, 12.8, 100, 300, 0.05, 0.1, 1), (8, 32, 12.8, 100, 300, 0.05, 0.1, 2), (8, 32, 12.8, 100, 600, 0.05, 0.1, 1), (8, 32, 12.8, 50, 300, 0.05, 0.2, 1)), sheet in (true, false)
        t = @elapsed r = reconnection_growth(; sheet, Nx, Ny, Lx = L, Ly = L, nppc, nsteps, dt, δ, seed)
        println("PROBE sheet ", (; Nx, Ny, L, nppc, nsteps, dt, δ, seed, sheet, t), " ", r.growth, " ", r.nsamples)
    end
end
