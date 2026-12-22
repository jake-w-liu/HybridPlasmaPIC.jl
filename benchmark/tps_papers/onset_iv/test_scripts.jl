# Run on request: benchmarks.yml with the input `tps_papers`.
using Test
include("measure.jl")

@testset "Measurement independent of dispersion poles" begin
    dt, cutoff = 0.5, 0.15
    t = (0:3999) .* dt
    ref = exp.((-0.0008 - 0.031im) .* t)
    fast = 0.31 .* cis.(-1.3 .* t)
    filtered = OnsetMeasurement.measure_lowpass(ref + fast, dt, cutoff)
    fit = OnsetMeasurement.fit_window(filtered, dt, 0.25, 0.85)
    @test abs(fit.gamma + 0.0008) < 3e-9
    @test abs(fit.omega - 0.031) < 3e-9
    @test fit.logamp_rms < 1e-6
    constant = fill(1.0 + 0.5im, 102)
    @test maximum(abs, OnsetMeasurement.measure_lowpass(constant, dt, cutoff) - constant) < 2e-13
    @test_throws ArgumentError OnsetMeasurement.measure_lowpass(ref[1:5], dt, cutoff)
    @test_throws ArgumentError OnsetMeasurement.measure_lowpass(ref, dt, 2pi)
    @test_throws ArgumentError OnsetMeasurement.fit_window(ref, dt, 1.0, 1.0)
end
