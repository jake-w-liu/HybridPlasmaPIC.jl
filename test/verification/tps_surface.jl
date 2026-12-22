# Specular linear response, in exp[+iωt]. Independent oracles: a direct velocity
# integral on the causal side, the Gaussian's exact resonant imaginary part, and
# the closed-form cold and static isotropic limits. Full archived pole comparison
# is separate from both these tests and the solver (benchmark/tps_papers/surface).
using HybridPlasmaPIC: TPSSurface
using Test

@testset "TPS specular nonretarded interface" begin
    S = TPSSurface
    f, rev, ctrl = (S.MatchedFamily(alpha = a) for a in (1, -1, 0))

    @testset "matched information, first unmatched moment" begin
        for m in (f, rev, ctrl, S.MatchedFamily(p = 3, U = 0.42, d = 0.55, alpha = 0.3))
            pop = S._populations(m)
            sy2 = 1 - m.U^2
            @test all(t -> t[1] > 0, pop)
            @test sum(w for (w, u, sx) in pop) ≈ 1
            @test abs(sum(w * u for (w, u, sx) in pop)) < 3e-15
            @test sum(w * sx^2 for (w, u, sx) in pop) ≈ 1 # x,z pressure
            @test sum(w * (sy2 + u^2) for (w, u, sx) in pop) ≈ 1
            @test abs(sum(w * u * sx^2 for (w, u, sx) in pop)) < 3e-15
            @test abs(sum(w * (u^3 + 3u * sy2) for (w, u, sx) in pop)) < 3e-15
            if m.p == 2
                # E[vᵧvₓ⁴] = 3∑w u T² distinguishes the two drift assignments.
                @test sum(3w * u * sx^4 for (w, u, sx) in pop) ≈ 1.5 * m.alpha * m.U * m.d^2 atol =
                    3e-15
            end
        end
    end

    @testset "causal and continued dielectric" begin
        U, d, a = 0.59, 0.81, 0.37
        m = S.MatchedFamily(; U, d, alpha = a)
        # p=2 decomposes into weights (1,2,1)/4. Integrate ε=1−E[(ω−KV)⁻²]
        # on the real VELOCITY line for Im(ω)<0, without rotating time or using
        # the package's mixture weights. ±12σ tails weigh <4e−33.
        for (q, k) in ((0.0, 0.17), (0.3, -0.13))
            z = 0.82 - 0.31im
            vstep = 0.01
            expected = 1.0 + 0.0im
            landau = 0.0
            for (T, w, sign_u) in ((1 - d, 0.25, 1), (1.0, 0.5, -1), (1 + d, 0.25, 1)), s in (-1, 1)
                weight = w * (1 + a * s) / 2
                sigma = sqrt(q^2 * T + k^2 * (1 - U^2))
                shift = k * s * sign_u * U
                for v = (-12+vstep/2):vstep:12
                    expected -=
                        weight * vstep * exp(-v^2 / 2) / (sqrt(2π) * (z - shift - sigma * v)^2)
                end
                # Imaginary part on the real axis for exp(+iωt), from the
                # first derivative of the Fourier transform of a Gaussian.
                x = (real(z) - shift) / sigma
                landau -= weight * sqrt(π / 2) * x * exp(-x^2 / 2) / sigma^2
            end
            @test S.bulk_dielectric(m, q, k, z) ≈ expected atol = 2e-12
            @test imag(S.bulk_dielectric(m, q, k, real(z))) ≈ landau atol = 2e-12
        end

        z = 0.79 + 0.026im # continued, positive damping side of the real axis
        for m in (f, rev, ctrl), k in (0.03, -0.1)
            # The even tangential marginal gives the SAME bulk dielectric along
            # y for both directions and for all three states, not for oblique K.
            @test S.bulk_dielectric(m, 0, k, z) ≈ S.bulk_dielectric(f, 0, -k, z) atol = 2e-13
        end
        @test abs(S.bulk_dielectric(f, 0.5, 0.1, z) - S.bulk_dielectric(f, 0.5, -0.1, z)) > 1e-3
        @test S.bulk_dielectric(f, 0.5, 0.1, z) ≈ S.bulk_dielectric(rev, -0.5, -0.1, z) atol = 2e-13
        @test S.bulk_dielectric(ctrl, 0.5, 0.1, z) ≈ S.bulk_dielectric(ctrl, 0.5, -0.1, z) atol =
            2e-13
    end

    @testset "uniform scale limits and exact static surface" begin
        z = 0.8 + 0.025im
        cold_eps = 1 - inv(z^2)
        for (q, k) in ((0.0, 0.0), (1e-9, -1e-8))
            @test S.bulk_dielectric(f, q, k, z) ≈ cold_eps atol = 2e-12
        end
        @test S.surface_denominator(f, 1e-8, z) ≈ 1 + inv(cold_eps) atol = 3e-7
        # U=d=0: static ε=1+1/(q²+k²). Integrating all normal wave numbers
        # gives D=1+|k|/√(1+k²), testing both the weight and the reciprocal ε.
        isotropic = S.MatchedFamily(U = 0, d = 0)
        for k in (1e-8, -0.015, 3.0)
            @test S.surface_denominator(isotropic, k, 0) ≈ 1 + abs(k) / hypot(1, k) atol = 2e-12
        end
        for q in (1e-6, 1e4)
            @test S.bulk_dielectric(isotropic, q, 0, 0) - 1 ≈ inv(q^2) rtol = 2e-7
        end
        # A finite answer is not necessarily resolved near the rotation angle.
        # At this frequency the coarse time nodes alias the near-cold integral.
        hard = 0.8 + 0.4im
        @test_throws "resol" S.bulk_dielectric(f, 1e-8, 0, hard; nt = 96)
        @test S.bulk_dielectric(f, 1e-8, 0, hard; nt = 640) ≈ 1 - inv(hard^2) atol = 5e-11
    end

    @testset "poles, doubled quadrature, reciprocity and contrasts" begin
        rplus, rminus = S.surface_pole(f, 0.1), S.surface_pole(f, -0.1)
        plus, minus = rplus.omega, rminus.omega
        for (r, k) in ((rplus, 0.1), (rminus, -0.1))
            @test max(r.residual, r.coarse_residual) < 5e-13
            @test r.refinement == abs(r.omega - r.coarse_omega) < 2e-10
            @test r.residual ≈ abs(S.surface_denominator(f, k, r.omega)) atol = 1e-14
            @test abs(S.surface_denominator(f, k, r.omega; nq = 96, nt = 192)) < 3e-12
        end
        rp, rm = S.surface_pole(rev, 0.1).omega, S.surface_pole(rev, -0.1).omega
        cp, cm = S.surface_pole(ctrl, 0.1).omega, S.surface_pole(ctrl, -0.1).omega
        @test rp ≈ minus atol = 2e-12
        @test rm ≈ plus atol = 2e-12
        @test cp ≈ cm atol = 2e-12
        @test imag(minus) < imag(cp) < imag(plus)
        c, cr, cc =
            S.damping_contrast(plus, minus), S.damping_contrast(rp, rm), S.damping_contrast(cp, cm)
        @test c.signed ≈ -cr.signed atol = 2e-12
        @test c.magnitude ≈ cr.magnitude atol = 2e-12
        @test abs(cc.signed) < 2e-12
        @test cc.ratio ≈ 1 atol = 1e-10
        @test c.ratio * cr.ratio ≈ 1 atol = 1e-10
        @test c.percent ≈ 100 * (c.ratio - 1)
        @test round(c.percent; digits = 1) == 40.9 # paper's reported relative-to-minus result

        # Halve k away from the headline point. The even shift away from the
        # cold surface frequency is O(|k|), while the complex odd split is O(k²).
        function offsets(k)
            p, m = S.surface_pole(f, k).omega, S.surface_pole(f, -k).omega
            return (p + m) / 2 - inv(sqrt(2)), p - m
        end
        even1, odd1 = offsets(0.002)
        even2, odd2 = offsets(0.001)
        @test abs(even1 / even2 - 2) < 0.02
        @test abs(odd1 / odd2 - 4) < 0.06
    end

    @testset "invalid inputs and unresolved results fail closed" begin
        for (kw, message) in (
            ((p = 0,), "p ≥ 1"),
            ((p = 2000,), "p ≥ 1"),
            ((U = NaN,), "U must be"),
            ((U = -0.1,), "U must be"),
            ((U = 1,), "U must be"),
            ((d = 1,), "d must be"),
            ((alpha = Inf,), "alpha must be"),
        )
            @test_throws message S.MatchedFamily(; kw...)
        end
        @test_throws "wave number must be finite" S.bulk_dielectric(f, NaN, 0, 1)
        @test_throws "wave number must be finite" S.bulk_dielectric(f, 1, Inf, 1)
        @test_throws "frequency must be finite" S.bulk_dielectric(f, 1, 0, Inf)
        @test_throws "singular Gaussian timescale" S.bulk_dielectric(f, 0, 0, 0)
        @test_throws "non-growing rotated-time envelope" S.bulk_dielectric(f, 1, 0.1, 0.8 + 1im)
        @test_throws "must be nonzero" S.surface_pole(f, 0)
        @test_throws "at least two" S.surface_pole(f, 0.1; nt = 1)
        @test_throws "at least two" S.surface_pole(f, 0.1; nq = 1)
        @test_throws "maxiter must be positive" S.surface_pole(f, 0.1; maxiter = 0)
        @test_throws "did not converge" S.surface_pole(f, 0.1; maxiter = 1)
        @test_throws "quadrature unresolved" S.surface_pole(f, 0.1; nq = 3)
        @test_throws "positive-frequency damped poles" S.damping_contrast(1 + 0.1im, 1)
        @test_throws "positive-frequency damped poles" S.damping_contrast(1 - 0.1im, 1 + 0.1im)
        @test_throws "not representable" S.damping_contrast(1 + 1e308im, 1 + 1e-308im)
    end
end
