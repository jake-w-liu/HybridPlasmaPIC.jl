# Runs of four instabilities. The validation cases 29 to 32 compare their growth with theory.
using HybridPlasmaPIC, Test, Main.TestSupport

@testset "Only a strong pressure along the field bends it" begin
    run(par, perp; nsteps) =
        firehose_growth(; vth_par = par, vth_perp = perp, N = 96, Lx = 19.2, nppc = 100, nsteps)
    unstable, stable = run(1.5, 0.3; nsteps = 700), run(1.0, 0.8; nsteps = 700)
    @test (unstable.unstable_theory, stable.unstable_theory) == (true, false)
    @test unstable.anisotropy ≈ 1.5^2 - 0.3^2
    @test unstable.wB0 == 9.6
    @test unstable.ratio_max == unstable.wperp_max / 9.6
    @test unstable.wperp_max >= unstable.wperp_final > 0
    @test (unstable.nsamples, stable.nsamples) == (700, 700)
    @test unstable.ratio_max > 0.02
    @test unstable.ratio_max > 8 * stable.ratio_max
    println("PROBE firehose ", (unstable.ratio_max, stable.ratio_max))
end

@testset "Only a strong pressure across the field excites cyclotron waves" begin
    run(par, perp) = ion_cyclotron_growth(;
        vth_par = par,
        vth_perp = perp,
        N = 96,
        Lx = 19.2,
        nppc = 100,
        nsteps = 700,
    )
    unstable, stable = run(0.4, 1.3), run(0.8, 0.9)
    # The limits of the ratio of the temperatures are 1.68 and 1.39.
    @test (unstable.unstable_theory, stable.unstable_theory) == (true, false)
    @test unstable.T_anisotropy ≈ (1.3 / 0.4)^2
    @test unstable.beta_par ≈ 0.32
    @test unstable.ratio_max > 0.02
    @test unstable.ratio_max > 8 * stable.ratio_max
    println("PROBE cyclotron ", (unstable.ratio_max, stable.ratio_max))
end

@testset "Opposed electron beams break up into filaments" begin
    run(u0; N = (8, 64), nppc = 40, nsteps = 300, Ly = 8pi) =
        weibel_growth(; u0, N, L = (4pi, Ly), nppc, nsteps)
    unstable, stable = run(0.6), run(0)
    @test (unstable.unstable_theory, stable.unstable_theory) == (true, false)
    @test unstable.anisotropy ≈ 36
    @test (unstable.nsamples, stable.nsamples) == (300, 300)
    @test unstable.wBz_max > 1e-2
    @test unstable.wBz_max > 50 * stable.wBz_max
    println("PROBE weibel ", (unstable.wBz_max, stable.wBz_max))
    # The longest wave of this box grows if (u0/vth)^2 exceeds 1/4. The number of markers is odd.
    small(u0) = weibel_growth(; u0, N = (5, 5), L = (4pi, 12pi), nppc = 1, nsteps = 1)
    @test (small(0.055).unstable_theory, small(0.045).unstable_theory) == (true, false)
end

@testset "A current sheet reconnects" begin
    small = (; Nx = 16, Ny = 32, nppc = 40, NB = 4)
    sheet = reconnection_growth(; small..., nsteps = 150, dt = 0.05)
    @test sheet.nsamples == 150
    @test sheet.growth == sheet.m1_max / sheet.m1_0
    uniform = reconnection_growth(; small..., sheet = false, nsteps = 150, dt = 0.05)
    println("PROBE reconnection ", (sheet.growth, uniform.growth))
    @test sheet.growth > 1.5
    # The first amplitude is that of the seeded flux.
    k, y = 2pi / 25.6, 25.6 / 32 .* (0:31)
    seed(y) = 0.05 * k * (sech((y - 6.4) / 0.5)^2 - sech((y - 19.2) / 0.5)^2)
    @test sheet.m1_0 ≈ sum(y -> (8 * seed(y))^2, y) rtol = 1e-12
    @test sheet.tearing_theory
    step(; options...) = reconnection_growth(; small..., nsteps = 1, options...)
    @test !step(; sheet = false).tearing_theory
    @test !step(; λ = 5).tearing_theory
end

@testset "Invalid parameters are refused" begin
    firehose(; options...) = () -> firehose_growth(; vth_par = 1, vth_perp = 1, options...)
    weibel(; options...) = () -> weibel_growth(; u0 = 1, options...)
    sheet(; options...) = () -> reconnection_growth(; options...)
    check_inputs(
        "N must be ≥ 8" => firehose(; N = 7),
        "vth_par must be finite and positive" => firehose(; vth_par = 0),
        "vth_perp must be finite and positive" => firehose(; vth_perp = 0),
        "Lx must be finite and positive" => firehose(; Lx = 0),
        "β_e must be finite and non-negative" => firehose(; β_e = -1),
        "exceeds the whistler-CFL limit" => firehose(; dt = 0.1),
        "both N components must be ≥ 4" => weibel(; N = (8, 3)),
        "u0 must be finite and non-negative" => weibel(; u0 = -1),
        "vth must be finite and positive" => weibel(; vth = 0),
        "c must be finite and positive" => weibel(; c = 0),
        "L[1] must be finite and positive" => weibel(; L = (0, 1)),
        "L[2] must be finite and positive" => weibel(; L = (1, 0)),
        # The limit holds for the diagonal wave, although each side alone allows this step.
        "exceeds the 2-D EM leapfrog limit" => weibel(; N = (64, 64), L = (2pi, 2pi), dt = 0.0173),
        "Nx must be ≥ 8" => sheet(; Nx = 7),
        "Ny must be ≥ 8" => sheet(; Ny = 7),
        "λ must be finite and positive" => sheet(; λ = 0),
        "B0 must be finite and positive" => sheet(; B0 = 0),
        "Ti must be finite and positive" => sheet(; Ti = 0),
        "Te must be finite and non-negative" => sheet(; Te = -1),
        "n_b must be finite and non-negative" => sheet(; n_b = -1),
        "δ must be finite and positive" => sheet(; δ = 0),
        "Lx must be finite and positive" => sheet(; Lx = 0),
        "Ly must be finite and positive" => sheet(; Ly = 0),
        "η must be finite and non-negative" => sheet(; η = -1),
        "Ly must exceed 4λ" => sheet(; λ = 10),
        "exceeds the 2-D whistler-CFL limit" => sheet(; dt = 0.1),
    )
    for run in (firehose, weibel, sheet)
        check_inputs(
            "nppc must be positive" => run(; nppc = 0),
            "nsteps must be ≥ 1" => run(; nsteps = 0),
            "dt must be finite and positive" => run(; dt = 0),
        )
    end
    check_inputs("NB must be ≥ 1" => firehose(; NB = 0), "NB must be ≥ 1" => sheet(; NB = 0))
end
