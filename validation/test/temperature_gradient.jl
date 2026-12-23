module TemperatureGradientTests
using Test
include(joinpath(@__DIR__, "..", "43_slab_temperature_gradient", "run.jl"))

@testset "The quadratures of the reference" begin
    # Tabulated values of J0, and its first zero.
    @test _ring_mean(1.0) ≈ 0.7651976865579666 atol = 1e-14
    @test _ring_mean(10.0) ≈ -0.2459357644513483 atol = 1e-14
    @test _ring_mean(2.404825557695773) ≈ 0 atol = 1e-14
    nodes, weights = _laguerre_rule(6)
    # Exact up to the power 11.
    @test [sum(weights .* nodes .^ k) for k = 0:11] ≈ factorial.(0:11) rtol = 1e-12
    speeds, weights = _speed_rule(320, 10.0)
    @test [sum(weights .* speeds .^ k) for k = 0:4] ≈ [1, 0, 1, 0, 3] atol = 1e-12
end

@testset "The modes agree with a separate script" begin
    # A Python program with other quadratures gave these frequencies and heat fluxes.
    for (cells, ω, flux) in (
        ((16, 8, 8), 0.0285283 + 0.0173422im, 0.516158),
        ((24, 12, 12), 0.0242944 + 0.0188559im, 0.528256),
        (nothing, 0.0198775 + 0.0191523im, 0.519031),
    )
        mode = _gradient_reference(cells)
        @test mode.ω ≈ ω atol = 2e-6
        @test mode.flux ≈ flux rtol = 1e-4
        @test norm(mode.potential) ≈ 1 rtol = 1e-12
    end
end

@testset "The fit of a known history" begin
    mode = _gradient_reference((16, 8, 8))
    mirror, times, ω = conj.(reverse(mode.potential)), 4.0 .* (0:30), 0.03 + 0.01im
    amplitude = 1e-5cis(0.7) .* cis.(-ω .* times)
    harmonics = [a .* mode.potential .+ conj(a) / 5 .* mirror for a in amplitude]
    flux = 0.4 .* abs2.(amplitude)
    flux[[1, end]] .= NaN
    fit = _gradient_fit((; times, harmonics, flux), mode)
    @test fit.ω ≈ ω rtol = 1e-10
    @test fit.flux ≈ 0.4 rtol = 1e-10
    @test fit.amplitude ≈ amplitude rtol = 1e-10
    @test fit.mirror ≈ fill(0.2, 31) rtol = 1e-10
    @test maximum(fit.rest) <= 1e-12
end

@testset "The markers carry the density, the temperature and the mode" begin
    mode = _gradient_reference((16, 8, 8))
    setting = (; _GRADIENT_BASE..., positions = 32, amplitude = 0.0)
    ions = _gradient_markers(setting, mode)
    volume = prod(_GRADIENT.lengths)
    @test sum(ions.weight) ≈ volume rtol = 1e-12
    # The mean of T(x) is one. The magnetic moments have a rule that is exact for the mean energy.
    @test sum(ions.weight .* ions.mu) ≈ volume rtol = 1e-3
    @test sum(ions.weight .* ions.vpar .^ 2) ≈ volume rtol = 1e-3
    # Heat that moves by a known path: E*sin²(k0*x) has the mean E/2.
    k0 = 2π / _GRADIENT.lengths[1]
    position, energy = copy(ions.X[1]), fill(3.0, length(ions.weight))
    before = position .- 1e-3 .* sin.(k0 .* position)
    @test _gradient_heat_flux(ions, energy, position, before, 0.5) ≈ 3e-3 rtol = 1e-3
end

@testset "A coarse run completes every check" begin
    # Far too coarse for the limits, so only the form of the result is tested.
    coarse = (;
        _GRADIENT_BASE...,
        positions = 8,
        speeds = 8,
        moments = 2,
        rows = (4, 4),
        steps = 4,
        duration = 16.0,
    )
    runs = (first = coarse, second = coarse)
    mktempdir() do dir
        checks = case_43_slab_temperature_gradient(dir; runs)
        # Two checks of the linear theory, and seven for each run.
        @test length(checks) == 2 + 2 * 7
        @test allunique(check.metric for check in checks)
        @test all(check -> isfinite(check.error), checks)
        @test all(check -> check.status == "pass", checks[1:2])
        # Equal settings give equal results.
        @test getfield.(checks[3:9], :measured) == getfield.(checks[10:16], :measured)
        changed = filter(check -> endswith(check.metric, "number_changed"), checks)
        @test all(check -> iszero(check.measured), changed)
        for name in (".csv", "_first.csv", "_second.csv", "_costs.csv")
            @test isfile(joinpath(dir, "43_slab_temperature_gradient$name"))
        end
    end
end
end
