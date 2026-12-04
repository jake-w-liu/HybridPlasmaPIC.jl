# SHK-CONVERGE — 1-D perpendicular-shock Mach sweep + convergence drivers.
#
#   • mach_sweep: each MA run is independently seeded, so a subcritical (1.2) and
#     the strongest supercritical (6) case stand for the default set. Supercritical
#     runs form a real, flux-frozen shock: |(Bz2/B0)/n2 − 1| < 6%, 2 < n2 < 4, and
#     Vs ≈ U0/(n2−1) within 8%.
#   • convergence_study: the MA=4 shock at N=256/512 and ppc=32/64; downstream
#     compression n2 agrees across both refinements within 12%.

using HybridPlasmaPIC, Test

@testset "SHK-CONVERGE Mach sweep + convergence" begin
    @testset "mach_sweep: subcritical and supercritical" begin
        res = mach_sweep(; MAs = [1.2, 6.0], nsteps = 600, seed = 1)
        @test [r.MA for r in res] == [1.2, 6.0]
        for r in res
            @info "mach_sweep" MA = r.MA n2 = r.n2 frozen = r.frozen_ratio Vs = r.Vs
            @test isfinite(r.n2) && isfinite(r.Bz2) && isfinite(r.frozen_ratio)
            @test 0.0 <= r.reflected_fraction <= 1.0
            if r.MA >= 2.0
                @test 2.0 < r.n2 < 4.0
                @test abs(r.frozen_ratio - 1) < 0.06
                Vs_mass = r.MA / (r.n2 - 1)
                @test isfinite(r.Vs)
                @test abs(r.Vs - Vs_mass) / Vs_mass < 0.08
            end
        end
    end

    @testset "convergence_study: Δx and ppc convergence at M_A=4" begin
        # One representative per validation family: tol range, non-finite count,
        # non-integer count.
        for (tol, Ns, ppcs) in (
            (-0.1, (64, 128), (2, 4)),
            (0.1, (64, NaN), (2, 4)),
            (0.1, (64, 128), (2, 4.5)),
        )
            @test_throws ArgumentError convergence_study(; MA = 4.0, Ns, ppcs, nsteps = 1, tol)
        end
        cv = convergence_study(; MA = 4.0, Ns = (256, 512), ppcs = (32, 64), nsteps = 500)
        @info "convergence_study" rel_grid = cv.rel_grid rel_ppc = cv.rel_ppc
        # each run is itself a real shock
        @test 2.0 < cv.n2_base < 4.0
        @test 2.0 < cv.n2_fine_N < 4.0
        @test 2.0 < cv.n2_fine_ppc < 4.0
        # converged: compression insensitive to Δx and to ppc within 12%
        @test cv.rel_grid < 0.12
        @test cv.rel_ppc < 0.12
        @test cv.rel_max < 0.12
        @test cv.converged
    end
end
