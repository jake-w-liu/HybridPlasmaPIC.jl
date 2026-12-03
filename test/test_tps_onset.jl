# Frozen positive-phase longitudinal susceptibility. Oracles below do not use paper
# outputs: Gaussian center/jump identities, linear ion mass scaling, and an integral
# of the injected number flux in (energy, pitch), independent of H(w)'s quadrature.
using HybridPlasmaPIC: TPSOnset
using Test

@testset "TPS frozen positive-phase dielectric" begin
    T = TPSOnset
    config = (;
        rise = 1.0,
        cutoff = 80.0,
        fall = 0.4,
        amplitude = 0.33,
        mirror_ratio = 1.6,
        length_m = 4e6,
        v0_m_s = 6e6,
        nu_s_inv = 50.0,
        emin_kev = 40.0,
        emax_kev = 180.0,
        number_flux_index = 3.5,
    )
    beam = T.ReflectedBeam(; config...)

    @testset "histogram mass, moments and input contracts" begin
        e = (
            counts = [10, 0, 60, 30],
            edges = [-3.0, -1.0, 0.0, 1.0, 4.0],
            count = 100,
            mean = 0.37,
            variance = 1.7,
        )
        i = (
            counts = [49, 52],
            edges = [-0.03, 0.0, 0.03],
            count = 101,
            mean = -0.001,
            variance = 0.00016,
        )
        state(e, i; kwargs...) = T.frozen_state(beam.t, 1.0, 1.01, 100, 1700, e, i; kwargs...)
        s = state(e, i)
        @test s.electron.weights == [0.1, 0.6, 0.3]
        @test length(s.electron.centers) == 3  # empty interior bin removed, both tails retained
        u = sum(s.electron.weights .* s.electron.centers)
        @test u ≈ e.mean atol = 3e-15
        @test sum(s.electron.weights .* (s.electron.centers .- u) .^ 2) + s.electron.sigma^2 ≈
              e.variance
        @test s.ion.centers == [i.mean] && s.ion.weights == [1.0] && s.ion.sigma^2 ≈ i.variance
        @test s.ne == 1 && s.ni == 1.01 && s.mass_ratio == 1700
        @test_throws ArgumentError state(e, i; bandwidth = sqrt(2.0))
        for bad in (
            (counts = [0, 0, 0, 0],),
            (counts = [1, -1, 90, 10],),
            (counts = [0, 0, 100, 0],),
            (count = 105,),
            (variance = NaN,),
            (edges = [0.0, 1.0],),
            (edges = [0.0, 1.0, 1.0, 2.0, 3.0],),
        )
            @test_throws ArgumentError state(merge(e, bad), i)
        end
        @test_throws ArgumentError state(e, merge(i, (variance = -1.0,)))
        @test_throws ArgumentError T.frozen_state(beam.t, 1, 1, 100, 1700, e, i)
        @test_throws ArgumentError T.GaussianMixture([0.0], [0.9], 0.35)
        @test_throws ArgumentError T.GaussianMixture([0.0], [1.0], big"1e-1000")
        @test_throws ArgumentError T.FrozenState(beam.t, s.ne, s.ni, 0.0, s.electron, s.ion)
        @test_throws ArgumentError T.prepare_response(
            T.FrozenState(beam.t - 0.2, s.ne, s.ni, s.mass_ratio, s.electron, s.ion),
            beam,
        )
    end

    @testset "causal Gaussian and finite ion mass" begin
        u, σ = 0.042, 0.018
        g = T.GaussianMixture([u], [1.0], σ)
        t = T.gaussian_transform(g, T.LegendreRule(16))
        val, slope = T.value_derivative(t, u)
        @test val ≈ -1 / σ^2 rtol = 1e-13
        @test slope ≈ -im * sqrt(pi / 2) / σ^3 rtol = 1e-13
        df(z) = -(z - u) * exp(-0.5 * ((z - u) / σ)^2) / (sqrt(2pi) * σ^3)
        x = 0.05
        @test imag(first(T.value_derivative(t, x))) ≈ pi * df(x) rtol = 2e-13
        z = x - 0.002im
        minus = first(T.value_derivative(t, z))
        plus = first(T.value_derivative(t, conj(z)))
        @test minus - conj(plus) ≈ 2pi * im * df(z) rtol = 3e-13  # lower Landau sheet
        e = T.GaussianMixture([0.2], [1.0], 1.5)
        s = T.FrozenState(beam.t, 1.11, 1.13, 1600, e, g)
        m = T.prepare_response(s, beam)
        heavy = T.prepare_response(T.FrozenState(beam.t, s.ne, s.ni, 2s.mass_ratio, e, g), beam)
        # At the ion mean I_i is real and exactly -1/σ_i²; heavy ions halve its amplitude.
        diff = first(T.response(m, u, true)) - first(T.response(heavy, u, true))
        @test diff ≈ -s.ni / (2s.mass_ratio * σ^2) rtol = 2e-13
        @test_throws ArgumentError T.response(m, -0.04 - 0.001im, true)
        @info "TPSOnset Gaussian jump and ion mass scaling" jump_error =
            abs(minus - conj(plus) - 2pi * im * df(z)) ion_scaling = real(diff)
    end

    @testset "reflected support and continuous relativistic inertia" begin
        lo, hi = T.beam_support(beam)
        @test lo < 0 && hi == 0
        @test T.beam_marginal(beam, lo) ==
              T.beam_marginal(beam, 0.0) ==
              T.beam_marginal(beam, 0.04) ==
              0.0
        @test issorted(T.beam_breakpoints(beam)) && extrema(T.beam_breakpoints(beam)) == (lo, hi)
        for w in (nextfloat(lo), 0.9lo, -1.0, -0.03, -1e-8)
            f = T.beam_marginal(beam, w; response_weight = false)
            h = T.beam_marginal(beam, w)
            # The density-weighted mean of 1/γ must lie within the incident energy bounds.
            inertia = 1 - (w * config.v0_m_s / 299792458.0)^2
            @test f >= 0 && f * inertia / (1 + config.emax_kev / 510.99895069) <= h + 2e-17
            @test h <= f * inertia / (1 + config.emin_kev / 510.99895069) + 2e-17
        end
        @test_throws ArgumentError T.beam_marginal(beam, NaN)
        @test_throws ArgumentError T.ReflectedBeam(; merge(config, (cutoff = 2.0,))...)
        @test_throws ArgumentError T.ReflectedBeam(; merge(config, (mirror_ratio = 0.9,))...)
        @test_throws ArgumentError T.ReflectedBeam(; config..., nenergy = 0)

        # Reintegrate in the opposite order. At fixed E the reflected pitch is in
        # [0,μc]; d(n_b) = 2a p(E) dE dμ/q times the delayed pulse. Ordinary
        # Simpson in E and pitch, split at the pulse knee, no marginal code or GL.
        function simpson(f, a, b, n)
            h = (b - a) / n
            return h / 3 * (f(a) + f(b) + sum((isodd(j) ? 4 : 2) * f(a + j * h) for j = 1:(n-1)))
        end
        function angular_check(z, n)
            c = config
            μc = sqrt(1 - 1 / c.mirror_ratio)
            D = 4c.length_m * c.nu_s_inv / (c.v0_m_s * (c.mirror_ratio - 1))
            p = c.number_flux_index
            norm = (p - 1) / (c.emin_kev^(1 - p) - c.emax_kev^(1 - p))
            return simpson(c.emin_kev, c.emax_kev, n) do E
                γ = 1 + E / 510.99895069
                q = (299792458 / c.v0_m_s) * sqrt(1 - γ^-2)
                knee = min(μc, (2c.fall * q) / (D + sqrt(D^2 + (2c.fall * q)^2)))
                kernel(μ) = begin
                    zvel = -q * μ
                    inertia = (1 - (zvel * c.v0_m_s / 299792458)^2) / γ
                    delay = D * μ / (q * (1 - μ^2))
                    return inertia * min(1.0, delay / c.fall) / (zvel - z)^2
                end
                return 2c.amplitude * norm * E^(-p) / q *
                       (simpson(kernel, 0, knee, n) + simpson(kernel, knee, μc, n))
            end
        end
        z = 0.04 - 0.001im
        direct = first(T.value_derivative(T.beam_transform(beam, T.LegendreRule(16)), z))
        a, b = angular_check(z, 128), angular_check(z, 512)
        @info "TPSOnset continuous reflected transform" direct angular = b coarse_error =
            abs(a - direct) fine_error = abs(b - direct)
        @test abs(b - direct) < abs(a - direct) / 50
        @test abs(b - direct) < 3e-9
    end

    @testset "warm-ion pole controls, continuation and failure" begin
        # Synthetic one-Gaussian species, not an emulation of particle preparation.
        # With cool finite-mass ions a Maxwellian at rest damps the positive IA pole;
        # electrons drifting past the wave can drive it, without a perturbed beam.
        ion = T.GaussianMixture([0.0], [1.0], 0.008)
        model(u, b) = T.prepare_response(
            T.FrozenState(b.t, 1, 1, 1600, T.GaussianMixture([u], [1.0], 1.5), ion),
            b,
        )
        damped = T.pole(model(0.0, beam), 0.14; perturbed_beam = false)
        m = model(0.2, beam)
        driven = T.pole(m, 0.14; perturbed_beam = false)
        @test damped.growth < 0 < driven.growth &&
              max(damped.dielectric_residual, driven.dielectric_residual) < 2e-10
        @test T.pole(m, 0.14).phase != driven.phase
        disabled = model(0.2, T.ReflectedBeam(; merge(config, (amplitude = 0.0,))...))
        @test T.pole(disabled, 0.14).phase ≈ driven.phase atol = 2e-14
        grid = [0.04, 0.14, 0.24, 0.34]
        rows = T.pole_grid(m, grid; perturbed_beam = false)
        for p in rows
            @test abs(p.phase - T.pole(m, p.K; perturbed_beam = false).phase) < 3e-14
            @test p.growth == p.K * imag(p.phase) && p.omega_real == p.K * real(p.phase)
        end
        @test_throws ArgumentError T.pole_grid(m, [0.04, 0.2])
        @test_throws ArgumentError T.pole_grid(m, reverse(grid))
        @test_throws ArgumentError T.pole(m, NaN)
        @test_throws ArgumentError T.pole(m, nextfloat(0.0))
        @test_throws ArgumentError T.pole(m, 0.14; start = 0.04 + 0.02im)
        @test_throws ErrorException T.pole(m, 50)  # no such acoustic pole in the search box
        @info "TPSOnset signed no-perturbed-beam poles" damped.growth driven.growth
    end
end

module TPSOnsetPoleTableTest
using Test
include(joinpath(@__DIR__, "../benchmark/tps_papers/onset/verify.jl"))
@testset "an equation root is not necessarily the tracked acoustic root" begin
    header = "case,K,phase_real,phase_imag,omega_real,growth,residual,dielectric_residual,iterations\n"
    row(z) = join(("case", 0.005, real(z), imag(z), 0.005real(z), 0.005imag(z), 0, 0, 3), ',')
    @test length(pole_table(header * row(0.04 - 0.001im))) == 1
    @test_throws "acoustic phase window" pole_table(header * row(203.43065646176973 + 0im))
end
end
