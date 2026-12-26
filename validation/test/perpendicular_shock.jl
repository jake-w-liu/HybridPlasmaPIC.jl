module PerpendicularShockTests
using Test
include(joinpath(@__DIR__, "..", "28_hybridvpic_perp_shock", "run.jl"))
include(joinpath(@__DIR__, "..", "25_leroy1982_perp_shock", "published.jl"))
include(joinpath(@__DIR__, "..", "25_leroy1982_perp_shock", "boundary_controls.jl"))

@testset "Case 28 pairs each seed on both meshes" begin
    path(nx, seed) = joinpath("run", "nx$(nx)_seed$seed", "shock_profiles.txt")
    paths = [path(nx, seed) for nx in (1600, 800) for seed = 8:-1:5]
    plan = _shock_plan(paths)
    @test plan.resolutions == [800, 1600]
    @test plan.seeds == [5, 6, 7, 8]
    @test plan.files[1600, 6] == path(1600, 6)
    @test_throws ErrorException _shock_plan([paths; first(paths)])
    @test_throws ErrorException _shock_plan(paths[2:end])
    @test_throws ErrorException _shock_plan([paths[2:end]; path(1600, 9)])
    @test_throws ErrorException _shock_plan(paths[1:4])
end

# A moving linear ramp. The flux (ux - speed) Bz - η ∂xBz is -1.5 everywhere, η = 1/2.
function ramp(time)
    x = collect(0.0:100.0)
    speed, η = 2.0, 0.5
    bz = clamp.(2 .+ speed * time .- x, 1.0, 3.0)
    slope = zeros(length(x))
    slope[2:end-1] .= (bz[3:end] .- bz[1:end-2]) ./ 2
    vx = @. speed + (-1.5 + η * slope) / bz
    raw = zeros(_SHOCK_PROFILE_LENGTH, length(x))
    raw[1, :] .= bz
    raw[4, :] .= bz
    raw[5, :] .= bz .* vx
    raw[8, :] .= 1 .+ bz .* vx .^ 2
    raw[9:10, :] .= 1
    raw[14, :] .= bz .+ (time - 16) / 8
    return _ShockProfileSnapshot(time, x, raw)
end

@testset "Shock-frame motion and temporal variations" begin
    history = ramp.(12:20)
    run = _shock_run(history; keep_series = true)
    @test run.frame.x == 2 .* (12:20)
    @test run.speed == 2 && run.compression == 3 && run.overshoot == 1
    @test run.resistivity ≈ 0.5
    @test run.profile == _shock_run(history).profile
    @test run.profile[14, :] == run.profile[4, :]
    @test all(iszero, run.temporal_rms[4, :])
    # The nine offsets -4:4 divided by 8 have mean square 60 / (9 * 64).
    @test all(isapprox.(run.temporal_rms[14, :], sqrt(5 / 48)))
    @test run.series[14, 1, 1] == 2.5 && run.series[14, 1, end] == 3.5
    @test_throws ErrorException _shock_run(history[1:end-1])
    @test_throws ErrorException _shock_run(reverse(history))
    means = _shock_ensemble([run, run])
    rms = run.temporal_rms
    a = (; means..., temporal_rms = _shock_profile_summary([rms, 3rms]))
    b = (; means..., temporal_rms = _shock_profile_summary([rms, rms]))
    @test a.temporal_rms.error ≈ rms
    @test _shock_difference("pe", a, b) == 0
    # Equal means can conceal different fluctuations. Normalize by the mean jump of two.
    @test _shock_difference("pe", a, b; statistic = :temporal_rms) ≈ sqrt(5 / 48) / 2
    # Both transverse magnetic components vanish. A spurious field must still be detected.
    changed = deepcopy(b)
    changed.profile.mean[2, :] .= 0.25
    scale = String(_SHOCK_CONTROL_SCALES.Bx)
    @test _shock_difference("Bx", changed, b; relative_to = scale) == 0.125
    @test _shock_difference("By", changed, b; relative_to = scale) == 0
    mktempdir() do dir
        series = _write_shock_series(dir, "shock", "local", 100, 7, run)
        summary = _write_shock_rms(dir, "shock", [("local", 100) => a])
        @test length(readlines(series)) == 1 + 9 * length(_SHOCK_WINDOW)
        @test length(readlines(summary)) == 1 + _SHOCK_PROFILE_LENGTH * length(_SHOCK_WINDOW)
    end
end

@testset "The reflected flux samples the complete interval ahead of the potential peak" begin
    sh = (; x = 0.0:4.0, Bz = [3, 3, 1, 1, 1], Ex = [-4, 0, 2, 0, 0], s = (; dx = 1.0))
    ps = (; x = ([1.0, 1.5, 2.0, 2.25],), v = ([8, -2, 5, 6],), weight = fill(0.25, 4))
    # The peak is at x = 1. Only the ion at x = 2 returns into the interval (1, 2].
    @test _leroy_quantities(sh, ps, 4.0, 3.0, 1.0) == (1.0, 0.25, 0.3125)
    @test_throws ErrorException _leroy_quantities(sh, ps, 4.0, 3.0, 4.0)
end

@testset "Case 25 distinguishes time RMS from uncertainty across seeds" begin
    # For -38:38 the mean square is 38 * 39 / 3. The two seed means are -2 and +2.
    histories = [[(t + offset, 1.0, 0.1) for t = -38:38] for offset in (-2.0, 2.0)]
    first_quantity, second, _ = _leroy_average(histories)
    @test first_quantity == (; value = 0.0, error = 2.0, rms = sqrt(494))
    @test second == (; value = 1.0, error = 0.0, rms = 0.0)
    @test_throws ErrorException _leroy_average(histories[1:1])
    @test_throws ErrorException _leroy_average([histories[1], histories[2][2:end]])
    mktempdir() do dir
        _write_leroy_histories(dir, "table1", histories)
        lines = readlines(joinpath(dir, "25_leroy1982_table1_histories.csv"))
        original = readlines(joinpath(dir, "25_leroy1982_time_histories.csv"))
        @test length(lines) == 1 + 2 * length(_LEROY_SAMPLES)
        @test length(original) == 1 + length(_LEROY_SAMPLES)
        @test lines[2] == "1," * original[2]
        @test lines[end] == "2,9.6,40.0,1.0,0.1"
    end
end

@testset "Figure 10 includes six later samples than Figure 7" begin
    @test _LEROY_MACH_SAMPLES == 20:102
    @test _LEROY_SAMPLES == 20:96
    histories = [[(t / 10, 1.0, 0.0) for t = 20:102] for _ = 1:2]
    @test first(_leroy_average(histories, _LEROY_MACH_SAMPLES)).value ≈ 6.1
    @test_throws ErrorException _leroy_average(histories)
    truncated = [h[1:77] for h in histories]
    @test_throws ErrorException _leroy_average(truncated, _LEROY_MACH_SAMPLES)
    mktempdir() do dir
        @test_throws ErrorException _write_leroy_histories(dir, "mach", histories)
        _write_leroy_histories(dir, "mach", histories, _LEROY_MACH_SAMPLES)
        lines = readlines(joinpath(dir, "25_leroy1982_mach_histories.csv"))
        @test length(lines) == 1 + 2 * 83
        @test lines[end] == "2,10.2,10.2,1.0,0.0"
    end
end

@testset "Leroy equation 7 from the moments without the electric field" begin
    # The two edges have densities 2 and 1. The magnetic pressure increments
    # are 5/2 and 3/2, the electron pressure increments are both 1, and the
    # transverse ion drift subtracts 2. Use V1 = 2 for a normalization of 1/2.
    sh = (; x = 0:2, Bz = [3, 2, 1], n = [3, 1, 1], pe = [3, 2, 1], uy = fill(0.5, 3))
    @test _leroy_potential_terms(sh, 2, 3) == (1.125, 1.375, 0.75, -1.0)
    # Reverse the first pressure increment. The peak is now at x=1.
    sh.pe[1] = 0
    @test _leroy_potential_terms(sh, 2, 3) == (0.875, 0.75, 0.5, -0.375)
    sh.n[2:3] .= 0
    @test_throws ErrorException _leroy_potential_terms(sh, 2, 3)
end
end # module
