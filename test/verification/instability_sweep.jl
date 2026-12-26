# Short runs of four instabilities on small grids. The validation cases 29 to 32 compare the growth
# with theory. The bounds leave a factor of three or more to the values measured here.
using HybridPlasmaPIC, Test, Main.TestSupport

@testset "Only a strong pressure along the field bends it" begin
    small = (; N = 32, Lx = 12.8, nppc = 100, dt = 0.04, nsteps = 400)
    unstable = firehose_growth(; vth_par = 2, vth_perp = 0.3, small...)
    stable = firehose_growth(; vth_par = 1, vth_perp = 0.8, small...)
    @test (unstable.unstable_theory, stable.unstable_theory) == (true, false)
    @test unstable.anisotropy ≈ 2^2 - 0.3^2
    @test unstable.wB0 == 6.4
    @test unstable.ratio_max == unstable.wperp_max / 6.4
    @test unstable.wperp_max >= unstable.wperp_final > 0
    @test (unstable.nsamples, stable.nsamples) == (400, 400)
    @test unstable.ratio_max > 0.2
    @test unstable.ratio_max > 20 * stable.ratio_max
end

@testset "Only a strong pressure across the field excites cyclotron waves" begin
    small = (; N = 24, Lx = 4.8, nppc = 50, nsteps = 200)
    unstable = ion_cyclotron_growth(; vth_par = 0.4, vth_perp = 2, small...)
    stable = ion_cyclotron_growth(; vth_par = 0.8, vth_perp = 0.9, small...)
    @test (unstable.unstable_theory, stable.unstable_theory) == (true, false)
    @test unstable.T_anisotropy ≈ (2 / 0.4)^2
    @test unstable.beta_par ≈ 0.32
    @test unstable.ratio_max > 0.1
    @test unstable.ratio_max > 20 * stable.ratio_max
end

@testset "Opposed electron beams break up into filaments" begin
    small = (; N = (4, 16), L = (2pi, 4pi), nppc = 20, nsteps = 250)
    unstable, stable = weibel_growth(; u0 = 0.6, small...), weibel_growth(; u0 = 0, small...)
    @test (unstable.unstable_theory, stable.unstable_theory) == (true, false)
    @test unstable.anisotropy ≈ 36
    @test (unstable.nsamples, stable.nsamples) == (250, 250)
    @test unstable.wBz_max > 1e-2
    @test unstable.wBz_max > 30 * stable.wBz_max
    # The longest wave of this box grows if (u0/vth)^2 exceeds 1/4. The number of markers is odd.
    step(u0) = weibel_growth(; u0, N = (5, 5), L = (4pi, 12pi), nppc = 1, nsteps = 1)
    @test (step(0.055).unstable_theory, step(0.045).unstable_theory) == (true, false)
end

@testset "The Harris seed is a discrete curl on the periodic grid" begin
    # The smallest allowed grid scarcely resolves either sheet. The odd grid
    # keeps its highest mode, and a broad sheet reaches the periodic seam.
    for T in (Float32, Float64), (nx, ny, width) in ((8, 8, 0.5), (9, 11, 2.0), (8, 32, 0.5))
        Lx, Ly, δ, λ = T(16), T(12), T(0.2), T(width)
        grid = FourierGrid((nx, ny), (Lx, Ly))
        B = ntuple(_ -> zeros(T, nx, ny), 3)
        particles = ParticleSet{2,T}(1)
        # Direct sine sum for the derivative of the trigonometric interpolant.
        # The unpaired even-grid Nyquist mode has zero slope at every node.
        y = Float64(Ly) .* (0:(ny-1)) ./ ny
        profile = [sech((s - Ly / 4) / λ)^2 - sech((s - 3Ly / 4) / λ)^2 for s in y]
        D = [
            -4π / (ny * Ly) * sum(m * sinpi(2m * (j - l) / ny) for m = 1:((ny-1)÷2)) for
            j = 1:ny, l = 1:ny
        ]
        slope = D * profile
        # Roundoff from summing up to ny modes and differentiating the rounded field.
        tol = 16ny * eps(T)
        for sheet in (false, true)
            HybridPlasmaPIC._harris_sheet!(
                particles,
                B,
                grid.L;
                sheet,
                λ,
                B0 = one(T),
                Ti = T(0.25),
                Te = T(0.25),
                n_b = T(0.2),
                δ,
                seed = 1,
            )
            base =
                sheet ? [tanh((s - Ly / 4) / λ) - tanh((s - 3Ly / 4) / λ) - 1 for s in y] : ones(ny)
            bx = [base[j] + δ * cospi(2i / nx) * slope[j] for i = 0:(nx-1), j = 1:ny]
            by = [δ * (2π / Lx) * sinpi(2i / nx) * profile[j] for i = 0:(nx-1), j = 1:ny]
            @test maximum(abs, B[1] - bx) < tol
            @test maximum(abs, B[2] - by) < tol
            @test iszero(B[3])
            divB = similar(B[1])
            divergence!(divB, B, grid)
            @test maximum(abs, divB) < tol
            # Flipping either seed component destroys the cancellation.
            divergence!(divB, (B[1], -B[2], B[3]), grid)
            @test maximum(abs, divB) > 100tol
        end
    end
end

@testset "A current sheet reconnects" begin
    small = (; Nx = 8, Ny = 32, Lx = 12.8, Ly = 12.8, δ = 0.2, nppc = 50, dt = 0.05)
    sheet = reconnection_growth(; small..., nsteps = 300)
    uniform = reconnection_growth(; small..., sheet = false, nsteps = 300)
    @test (sheet.nsamples, uniform.nsamples) == (300, 300)
    @test (sheet.tearing_theory, uniform.tearing_theory) == (true, false)
    @test sheet.growth == sheet.m1_max / sheet.m1_0
    @test sheet.growth > 5
    @test uniform.growth < 5 / 3
    # The first amplitude is that of the seeded flux.
    k, y = 2pi / 12.8, 0.4 .* (0:31)
    seed(y) = 0.2 * k * (sech((y - 3.2) / 0.5)^2 - sech((y - 9.6) / 0.5)^2)
    @test sheet.m1_0 ≈ sum(y -> (4 * seed(y))^2, y) rtol = 1e-12
    # A sheet as wide as this one is stable against the longest wave of the box.
    @test !reconnection_growth(; small..., nsteps = 1, λ = 3).tearing_theory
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
