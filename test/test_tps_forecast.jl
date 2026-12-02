# Oracles: number-flux moments for an isotropic cone; independent frozen-beam and
# causal-time Gaussian transforms; conservation of the exact imposed current increment.
using HybridPlasmaPIC: TPSForecast, TPSOnset
using Test

@testset "Prospective core response and source impulse" begin
    F = TPSForecast
    T = TPSOnset
    cfg = (
        rise = 1.1,
        cutoff = 90.0,
        fall = 0.27,
        amplitude = 0.38,
        mirror_ratio = 1.65,
        length_m = 3.5e6,
        v0_m_s = 6.1e6,
        nu_s_inv = 41.0,
        emin_kev = 47,
        emax_kev = 163,
        number_flux_index = 3.7,
    )
    b = T.ReflectedBeam(; cfg...)
    d = F.FallDriver(b; cfg.rise, cfg.cutoff)
    # At the start of the fall the forward flux is A, reflected flux −A mu_c².
    plateau = F.beam_moments(d, cfg.cutoff)
    @test plateau.ambient_density ≈ 1 atol = 5e-15
    @test plateau.current ≈ cfg.amplitude * (1 - b.muc^2) atol = 5e-15
    @test F.beam_moments(d, cfg.cutoff + 1000).beam_number == 0
    @test_throws DomainError F.beam_moments(d, cfg.cutoff - 0.01)
    @test_throws ArgumentError F.FallDriver(b; rise = cfg.rise, cutoff = cfg.cutoff + 0.001)
    term = T.beam_transform(b, T.LegendreRule(32))
    for u in (0.029, 0.043, 0.056), eta in (1e-10, 0.003)
        z = complex(u, eta)
        @test F.core_beam_response(d, b.t, z) ≈ first(T.value_derivative(term, z)) atol = 2e-13
    end
    @test_throws DomainError F.core_beam_response(d, b.t, 0.04 + 0.0im)
    @test_throws DomainError F.core_beam_response(d, b.t, 0.0 + 0.01im)
    @test F.core_beam_response(d, cfg.cutoff + 1000, 0.04 + 0.01im) == 0
    q = T.GaussianMixture([-0.03, 0.04, 0.08], [0.45, 0.45, 0.1], 0.017)
    ref = T.gaussian_transform(q, T.LegendreRule(24))
    for u in (0.005, 0.029, 0.04, 0.055, 0.121)
        exact, _ = T.value_derivative(ref, complex(u, F.UPPER_SHIFT))
        @test F.susceptibility(q, u) ≈ real(exact) atol = 3e-10
        @test F.slope(q, u) ≈ imag(first(T.value_derivative(ref, u))) / pi atol = 3e-10
    end
    # Dawson cancellation and the change to its tail expansion have a separate
    # Gaussian time-integral oracle on both sides of the split.
    for x in (-12.0, -8.01, -7.99, 0.0, 7.99, 8.01, 12.0)
        width = 0.12
        u = 0.04
        g = T.GaussianMixture([u - sqrt(2) * width * x], [1.0], width)
        expected = real(
            first(
                T.value_derivative(
                    T.gaussian_transform(g, T.LegendreRule(32)),
                    complex(u, F.UPPER_SHIFT),
                ),
            ),
        )
        @test F.susceptibility(g, u) ≈ expected atol = 5e-11
    end
    s = T.FrozenState(
        cfg.cutoff + 0.07,
        1.02,
        1.05,
        1800,
        T.GaussianMixture([-0.32, 0.28], [0.4, 0.6], 0.33),
        T.GaussianMixture([0.001], [1.0], 0.014),
    )
    m = F.Forecast(s, d, 2.1)
    r = F.forecast_state(m, s.t)
    p = F.forecast_state(m, b.t)
    @test r.added == 0 && r.impulse == 0 && isnothing(r.source)
    @test F.core_minimum(r) == F.snapshot_core(s, d)
    @test F.electron_slope(r, 0.04) ≈ F.slope(s.electron, 0.04) atol = 3e-15
    @test_throws ArgumentError F.snapshot_core(s, d; skew = NaN)
    # The contemporaneous signed GC3 susceptibility has an independent causal-time
    # oracle: the Gaussian transform acquires 1 + skew*(-im*σ*τ)^3/6, not a drift.
    sig = 0.13
    u0 = 0.012
    skew = -0.24
    base = T.gaussian_transform(T.GaussianMixture([u0], [1.0], sig), T.LegendreRule(32))
    for u in (-0.08, 0.01, 0.041, 0.12)
        z = complex(u, F.UPPER_SHIFT)
        oracle = sum(
            base.coefficient[j] * exp(im * z * τ) * (1 + skew * (-im * sig * τ)^3 / 6) for
            (j, τ) in pairs(base.s)
        )
        @test F.real_gaussian_term((u - u0) / (sqrt(2) * sig), sig; skew) ≈ real(oracle) atol =
            8e-12
    end
    @test p.added > 0 && p.impulse < 0 && F.beam_moments(d, b.t).current == p.current
    @test r.ne + p.added ≈ p.ne atol = 8eps()
    @test p.current != r.current
    am = F.forecast_moments(p)
    @test abs(am.increment_error) < 1e-13 && abs(am.current_residual) > 1e-5 # not projected onto neutrality
    for shape in (0.0, 0.3, 0.7)
        bm = F.forecast_moments(p; shape)
        @test bm.electron_mean ≈ am.electron_mean atol = 1e-14
        @test bm.electron_variance ≈ am.electron_variance atol = 1e-14
    end
    fine = F.forecast_state(F.Forecast(s, d, 2.1; steps_per_tenth = 1000), b.t)
    @test abs(fine.impulse - p.impulse) < 2e-8
    @test_throws ArgumentError F.forecast_state(m, s.t - 0.001)
    @test_throws ArgumentError F.Forecast(s, d, 0.0)
    @test_throws ArgumentError F.forecast_moments(r; shape = 1.01)
    @test_throws DomainError F.core_minimum(p; lo = -0.1)
    @test_throws ArgumentError F.forecast_crossing(m, s.t)
    @test F.dominant_minimum(x -> 1.0, x -> (unused = x,); points = 21, lo = 0.0, hi = 1.0) ===
          nothing
    @test F.dominant_minimum(
        x -> x - 0.5,
        x -> (a = x, b = -x);
        points = 21,
        lo = 0.0,
        hi = 1.0,
    ).phase == 0.5
    @test_throws ErrorException F.dominant_minimum(
        x -> NaN,
        x -> (a = x,);
        points = 21,
        lo = 0.0,
        hi = 1.0,
    )
    @test_throws ErrorException F.bisect(x -> x + 1, 0.0, 1.0; xtol = 1e-12)
    @info "causal source impulse" p.impulse p.added am.increment_error
end
