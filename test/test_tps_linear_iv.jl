using Test
using HybridPlasmaPIC: TPSLinearIV as IV
include(joinpath(@__DIR__, "..", "benchmark", "tps_papers", "onset_iv", "measure.jl"))

@testset "Causal trapezoidal Vlasov response" begin
    # Constant kernel G=g, F=1: CN multiplier exactly determines every sample.
    for n in (1, 2, 63, 64, 65, 128, 629)
        dt, g = 0.015, 0.4 + 0.7im
        cn = (1 - dt * g / 2) / (1 + dt * g / 2)
        sol = IV.volterra_field(fill(g, n), ones(n), dt)
        @test maximum(abs.(sol .- cn .^ (0:(n-1)))) < 2e-13
    end
    # OneTo{BigInt} has a BigInt length even when its samples fit in a small FFT.
    wide = Base.OneTo(big(65))
    @test (@inferred IV.volterra_field(zeros(65), wide, 0.01)) == 1:65
    # First grid fits in Int until padding the ComplexF64 buffer; the second
    # length itself cannot fit. A NaN first sample makes a late check fail fast.
    for samples in (typemax(Int) ÷ sizeof(ComplexF64), big(typemax(Int)) + 1)
        huge = LinRange(NaN, NaN, samples)
        @test_throws OverflowError IV.volterra_field(huge, huge, 0.01)
    end
    # Independently assemble a nonconstant complex convolution by direct summation
    # across direct/FFT boundaries. No use of the marcher or residual evaluator.
    n, dt = 515, 0.03
    g = [sin(i / 13) + 0.2im * cos(i / 17) for i = 1:n]
    target = [exp((-0.2 - 2im) * (i - 1) * dt) for i = 1:n]
    rhs = copy(target)
    for i = 2:n, j = 1:i
        rhs[i] += (j == 1 || j == i ? 0.5 : 1) * dt * g[i-j+1] * target[j]
    end
    result = IV.volterra_field(g, rhs, dt)
    @test maximum(abs.(result - target)) < 4e-14
    @test IV.sampled_defect(g, rhs, result, dt, 1:n) < 4e-14
    result[222] += 0.1
    @test IV.sampled_defect(g, rhs, result, dt, [222]) > 0.02
    # Just above a singular later diagonal, assembling both trapezoid endpoints
    # at t=0 used to turn this first value into 2.0.
    @test first(IV.volterra_field([nextfloat(-2.0), 0.0], [1.234567, 0.0], 1.0)) == 1.234567
    @test IV.volterra_field([-2.0], [1.0], 1.0) == [1.0]
    @test_throws ArgumentError IV.volterra_field([0.0], [big(2.0)^2048], 1.0)
    @test_throws ArgumentError IV.volterra_field([-2.0, 0], [1.0, 1], 1.0)
    @test_throws ArgumentError IV.volterra_field([0], [1, 0], dt)
    @test_throws ArgumentError IV.volterra_field([0, Inf], [1, 0], dt)
    @test_throws ArgumentError IV.volterra_field([0], [1], 0.0)
    @test_throws ArgumentError IV.sampled_defect(g, rhs, result, dt, Int[])
end

@testset "Normalized ambient and response-weighted beam transforms" begin
    K, dt, n = 0.31, 0.04, 257
    t = (0:(n-1)) .* dt
    ce = IV.gaussian_characteristic([0.1, -0.3], [0.4, 0.6], 0.8, K, dt, n)
    ci = IV.gaussian_characteristic([-0.2], [1.0], 0.02, K, dt, n)
    exact =
        exp.(-0.5 .* (0.8 .* K .* t) .^ 2) .*
        (0.4 .* cis.(-0.1 .* K .* t) .+ 0.6 .* cis.(0.3 .* K .* t))
    @test maximum(abs.(ce - exact)) < 8e-16
    @test_throws ArgumentError IV.gaussian_characteristic([0], [-1.0], 1.0, K, dt, n)
    @test_throws ArgumentError IV.gaussian_characteristic([0], [1.0], NaN, K, dt, n)
    # Shifted triangular beam: transform is mass*sinc²(Kt*w_half/2)*exp(-iKt*w_center).
    # Choose aligned knots, including exclusively negative velocities. No implicit mass rescale.
    dv = 2pi / (K * dt * nextpow(2, 4n))
    mid, half = -25dv, 15dv
    h = v -> 0.6 * max(0, 1 - abs(v - mid) / half)
    b = IV.beam_characteristic(h, (mid - half, mid + half), K, dt, n)
    ref = @. 0.6 * half * cis(-K * t * mid) * sinc(K * t * half / (2pi))^2
    # Infinite-resolution triangle vs its point-sampled trapezoidal transform.
    @test b.recurrence_time >= 4(n - 1) * dt
    @test b.response[1] ≈ ref[1]
    @test maximum(abs.(b.response - ref)) / real(ref[1]) < 0.002
    bf = IV.beam_characteristic(h, (mid - half, mid + half), K, dt, n; padding = 16)
    @test maximum(abs.(bf.response - ref)) < maximum(abs.(b.response - ref)) / 14
    @test_throws ArgumentError IV.beam_characteristic(h, (-1e4, 0), K, dt, n)
    @test_throws ArgumentError IV.beam_characteristic(w -> -1.0, (-5.0, -1.0), K, dt, n)
    @test_throws ArgumentError IV.beam_characteristic(h, (0.0, 1e-10), K, dt, n)
    @test_throws OverflowError IV.beam_characteristic(
        h,
        (-1.0, 1.0),
        K,
        dt,
        2;
        padding = typemax(Int) ÷ 2,
    )
    s = IV.neutral_seed_field(ce, ci, b.response, 1.0, 1.1, 1836.0, K, dt)
    @test s.field[1] == 0
    @test s.defect < 2e-13
    # Two cold stationary ambient species have identical characteristic functions.
    cold = LinRange(1.0, 1.0, big(65))
    neutral = IV.neutral_seed_field(cold, ones(65), zeros(65), 1.0, 1.0, 1836.0, K, dt)
    @test iszero(neutral.field) && iszero(neutral.defect)
    s2 = IV.neutral_seed_field(ce, ci, b.response, 1.0, 1.1, 1836.0, K, dt; amplitude = 7.0e-12)
    @test s2.field ≈ 7 .* s.field rtol = 1e-12
    @test_throws DimensionMismatch IV.neutral_seed_field(
        ce,
        ci,
        b.response[1:4],
        1.0,
        1.1,
        1836.0,
        K,
        dt,
    )
end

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

module IVInputChecks
using Test
include(joinpath(@__DIR__, "..", "benchmark", "tps_papers", "onset", "load_inputs.jl"))

@testset "The primary adapters share a freeze time and measured moments" begin
    driver = Dict(
        "rise" => 1.0,
        "cutoff" => 160.0,
        "fall" => 0.15,
        "amplitude" => 0.41,
        "mirror_ratio" => 1.64,
        "length_m" => 2.0e7,
        "v0_m_s" => 5.5e6,
        "nu_s_inv" => 58.0,
        "emin_kev" => 50.0,
        "emax_kev" => 200.0,
        "number_flux_index" => 4.0,
        "bath_proton_mass_ratio" => 1836.0,
    )
    h = Dict{String,Any}(
        "t" => driver["cutoff"] + driver["fall"],
        "ne" => 1.0,
        "ni" => 1.0,
        "nref" => 10,
        "beam_current" => 0.0,
    )
    for (sp, mean, var) in (("e", 0.2, 1.7), ("i", -0.001, 0.0002))
        h["N"*sp] = 10
        h[sp*"_counts"] = [4, 6]
        h[sp*"_edges"] = [-1.0, 0.0, 1.0]
        h[sp*"_parallel_mean"] = mean
        h[sp*"_parallel_variance"] = var
    end
    raw = Dict("observations" => Dict("case" => h), "driver" => driver, "input_sha256" => Dict())
    data = reconstruct_onset_states(raw, 16)
    state = data.states["case"]
    @test state.t == data.beam.t == h["t"]
    @test TPSOnset.moments(state.electron).mean ≈ 0.2
    @test TPSOnset.moments(state.electron).variance ≈ 1.7
    @test TPSOnset.moments(state.ion).mean ≈ -0.001
    @test TPSOnset.moments(state.ion).variance ≈ 0.0002
    h["t"] = prevfloat(h["t"])
    @test_throws "wrong freeze time" reconstruct_onset_states(raw, 16)
    h["t"] = data.beam.t
    h["e_counts"] = [4, 5]
    @test_throws ArgumentError reconstruct_onset_states(raw, 16)
end
end
