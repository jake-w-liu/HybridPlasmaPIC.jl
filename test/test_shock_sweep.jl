# SHK-SWEEP — Phase 11 (1-D) collisionless perpendicular-shock Mach sweep.
#
# Drives the reflecting-wall PerpShock model at M_A = 1.2 (subcritical, finite
# diagnostics only) and M_A = 4 (supercritical): frozen-in ratio
# (Bz2/B0)/n2 ≈ 1 (<5%), compression 1 < n2 < 4, mass-flux-consistent speed
# Vs ≈ U0/(n2−1) (<8%), and fluid RH compressing more than the kinetic shock.
# Three M_A = 4 seeds bound the kinetic-noise spread of n2 (std/mean < 15%).

using HybridPlasmaPIC, Test, Statistics

@testset "SHK-SWEEP perpendicular-shock Mach sweep" begin
    @test_throws ArgumentError run_perp_shock(; MA = 0.0)
    @test_throws ArgumentError run_perp_shock(; MA = NaN)
    for kw in (
        (; γe = 1.0),
        (; Te = -0.1),
        (; η = NaN),
        (; η = -0.1),
        (; vthi = NaN),
        (; vthi = -0.1),
        (; N = 2),
        (; nppc = 0),
        (; nsteps = -1),
    )
        @test_throws ArgumentError run_perp_shock(; MA = 4.0, kw...)
    end

    sub, first_run = perp_shock_sweep((1.2, 4.0); nsteps = 700, seed = 1)
    @test (sub.MA, first_run.MA) == (1.2, 4.0)
    @test isfinite(sub.n2) && isfinite(sub.Bz2) && isfinite(sub.Vs)

    runs = [
        first_run
        [(; MA = 4.0, run_perp_shock(; MA = 4.0, nsteps = 700, seed = s)...) for s = 2:3]
    ]
    r = runs[1]
    @info "M_A=4 shock" n2 = r.n2 Bz2 = r.Bz2 Vs = r.Vs X_rh = r.X_rh frozen = r.frozen_ratio
    @test isfinite(r.n2) && isfinite(r.Bz2) && isfinite(r.Vs)
    @test 1.0 < r.n2 < 4.0                      # compressed, below strong-shock limit
    @test abs(r.frozen_ratio - 1) < 0.05        # flux frozen to the flow
    Vs_mass = 4.0 / (r.n2 - 1)                  # U0 = M_A·v_A with v_A = 1
    @test abs(r.Vs - Vs_mass) / Vs_mass < 0.08  # reported speed ⇔ mass conservation
    @test r.X_rh > r.n2                         # fluid RH compresses more than kinetic
    @test 0.0 <= r.reflected_fraction <= 1.0

    n2s = [x.n2 for x in runs]
    @info "M_A=4 seed spread" n2s mean = mean(n2s) std = std(n2s)
    @test std(n2s) / mean(n2s) < 0.15
end
