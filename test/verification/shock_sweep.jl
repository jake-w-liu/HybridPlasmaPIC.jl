# Shock runs in one dimension and the sweeps over them.
using HybridPlasmaPIC, Test, Main.TestSupport

const H = HybridPlasmaPIC

@testset "A shock in front of a wall compresses the frozen field" begin
    options = (MA = 4, N = 200, Lx = 80.0, nppc = 32, vthi = 0.4, Te = 0.2)
    check = reproduce_established_shock(; nsteps = 400, options...)
    @test check.pass
    @test check.reference == (; frozen_ratio = 1)
    result = check.measured
    # A resolved shock compresses more than twice, and less than the limit 4 of a gas.
    @test 2 < result.n2 < 4
    @test result.frozen_ratio ≈ 1 rtol = 0.05
    @test result.Bz2 ≈ result.frozen_ratio * result.n2
    # The mass flux gives the speed of the front, and the front has moved with it from the wall.
    @test result.Vs ≈ 4 / (result.n2 - 1)
    @test result.xf ≈ 8 * result.Vs rtol = 0.35
    @test result.M_real ≈ 4 + result.Vs
    upstream = MHDState(1.0, result.M_real, 0.0, 0.4^2 + 0.2, 0.0, 1.0)
    @test result.X_rh ≈ rankine_hugoniot(upstream, 5 / 3).X
    @test 0 < result.reflected_fraction < 0.5
    @test 0 < result.reflected_flux < 0.5
    # No run reaches the frozen field exactly.
    @test !reproduce_established_shock(; nsteps = 400, rtol = 0, options...).pass
    # The seed determines the run.
    short(; change...) = run_perp_shock(; options..., nsteps = 3, change...)
    @test isequal(short(), short())
    @test !isequal(short(), short(; seed = 2))
    # New ions replace the ones that have left a short box.
    box = (N = 60, Lx = 12.0, nsteps = 150)
    @test !isequal(short(; box...), short(; box..., inject = true))
    # Without compression there is no speed of the shock and nothing that depends on it.
    for start in map(seed -> short(; nsteps = 0, nppc = 2, seed), 1:4)
        unknown = (:Vs, :X_rh, :reflected_fraction, :reflected_flux, :M_real)
        @test all(isnan, start[unknown]) == (start.n2 <= 1)
        @test start.frozen_ratio ≈ start.Bz2 / start.n2
    end
    @test_throws "rtol must be" reproduce_established_shock(; rtol = -1)
end

@testset "A sustained shock keeps the compression of its jump conditions" begin
    times, inflow = Float64[], Float64[]
    function observe(step, time, sh, ps)
        push!(times, time)
        step == 400 && push!(inflow, sum(sh.n[sh.x.>80]) / count(>(80), sh.x))
    end
    options = (MA = 6.0, N = 128, Lx = 100.0, nppc = 60, t_avg_start = 6)
    result = run_perp_shock_rh(; nsteps = 400, observe, options...)
    @test times ≈ 0.02 .* (1:400)
    # The injected ions keep the density in front of the shock.
    @test only(inflow) ≈ 1 rtol = 0.1
    @test result.nsamples == 6
    @test result.M_real ≈ 6
    @test result.compression ≈ result.X_rh rtol = 0.08
    upstream = MHDState(1.0, 6.0, 0.0, 1.0, 0.0, 1.0)
    @test result.X_rh ≈ rankine_hugoniot(upstream, 5 / 3).X
    @test 1.1 < result.overshoot < 1.9
    @test 0 < result.reflected_flux < 0.5
    @test all(>(0), result[(:compression_std, :overshoot_std, :reflected_flux_std)])
    # No sample is taken before the average starts.
    empty = run_perp_shock_rh(; nsteps = 1, options...)
    @test empty.nsamples == 0
    @test all(isnan, empty[(:compression, :overshoot, :reflected_flux, :compression_std)])
end

@testset "A shock at rest between two baths ($closure)" for closure in (:polytropic, :energy)
    options = (MA = 4.0, N = 128, Lx = 100.0, nppc = 60, t_avg_start = 6)
    result = run_perp_shock_leroy(; nsteps = 400, closure, options...)
    @test result.nsamples == 6
    @test result.M_real == 4
    @test result.compression ≈ result.X_rh rtol = 0.1
    @test 1 < result.overshoot < 1.9
    @test 0 < result.reflected_flux < 0.5
end

@testset "A sweep holds one run for every Mach number" begin
    options = (N = 64, Lx = 30.0, nsteps = 2)
    run(MA, nppc) = (; MA, run_perp_shock(; MA, nppc, options...)...)
    @test isequal(perp_shock_sweep([2.0, 3.0]; nppc = 5, options...), [run(2.0, 5), run(3.0, 5)])
    @test isequal(mach_sweep(; MAs = [2, 3], options...), [run(2.0, 32), run(3.0, 32)])
end

@testset "The convergence study compares two grids and two numbers of ions" begin
    options = (MA = 3.0, Lx = 30.0, nsteps = 3)
    study(; change...) = convergence_study(; Ns = (64, 96), ppcs = (4, 9), options..., change...)
    result = study(; tol = 1e-9)
    runs = map(((64, 4), (96, 4), (64, 9))) do (N, nppc)
        run_perp_shock(; N, nppc, options...)
    end
    @test isequal((result.base, result.grid, result.ppc), runs)
    base, grid, ppc = map(run -> run.n2, runs)
    @test (result.n2_base, result.n2_fine_N, result.n2_fine_ppc) == (base, grid, ppc)
    @test result.rel_grid ≈ abs(grid / base - 1)
    @test result.rel_ppc ≈ abs(ppc / base - 1)
    @test result.rel_max == max(result.rel_grid, result.rel_ppc)
    @test !result.converged
    @test study(; tol = 2 * result.rel_max).converged
    check_inputs(
        "Ns must hold exactly two resolutions" => () -> study(; Ns = (64,)),
        "ppcs must hold exactly two ppc values" => () -> study(; ppcs = (1, 2, 3)),
        "tol must be finite and non-negative" => () -> study(; tol = -1),
        "tol must be finite and non-negative" => () -> study(; tol = Inf),
        "Ns[1] must be a positive integer" => () -> study(; Ns = (0, 64)),
        "Ns[2] must be a positive integer" => () -> study(; Ns = (64, 0)),
        "ppcs[1] must be a positive integer" => () -> study(; ppcs = (0, 1)),
        "ppcs[2] must be a positive integer" => () -> study(; ppcs = (1, 0)),
    )
end

@testset "Mean, spread and median of the samples" begin
    @test H._avg_std([1.0, 2.0, 6.0]) == (3.0, sqrt(14 / 3))
    @test H._median([5.0, 1.0, 2.0]) == 2
    @test H._median([5.0, 1.0, 2.0, 3.0]) == 2.5
end

@testset "Invalid runs are rejected" begin
    wall(; change...) = () -> run_perp_shock(; MA = 4, N = 8, nppc = 1, nsteps = 0, change...)
    rh(; change...) = () -> run_perp_shock_rh(; MA = 4, N = 8, nppc = 1, nsteps = 1, change...)
    leroy(; change...) =
        () -> run_perp_shock_leroy(; MA = 4, N = 8, nppc = 1, nsteps = 1, change...)
    check_inputs(
        "N must be at least 3" => wall(; N = 2),
        "nppc must be positive" => wall(; nppc = 0),
        "nsteps must be non-negative" => wall(; nsteps = -1),
        "MA must be finite and positive" => wall(; MA = 0),
        "Lx must be finite and positive" => wall(; Lx = 0),
        "vthi must be finite and non-negative" => wall(; vthi = -1),
        "N must be ≥ 8" => rh(; N = 7),
        "nppc must be positive" => rh(; nppc = 0),
        "nsteps must be ≥ 1" => rh(; nsteps = 0),
        "MA must be finite and positive" => rh(; MA = Inf),
        "Lx must be finite and positive" => rh(; Lx = 0),
        "β must be finite and non-negative" => rh(; β = -1),
        "no compressive RH shock at MA=0.5" => rh(; MA = 0.5),
        "N must be ≥ 8" => leroy(; N = 7),
        "nppc must be positive" => leroy(; nppc = 0),
        "nsteps must be ≥ 1" => leroy(; nsteps = 0),
        "MA must be finite and positive" => leroy(; MA = -1),
        "Lx must be finite and positive" => leroy(; Lx = 0),
        "β must be finite and non-negative" => leroy(; β = -1),
        "window must be finite and positive" => leroy(; window = 0),
        "dt must be finite and positive" => leroy(; dt = 0),
        "no compressive RH shock at MA=0.5" => leroy(; MA = 0.5),
        "exceeds the whistler-CFL limit" => leroy(; N = 1000),
        "closure must be :polytropic or :energy" => leroy(; closure = :none),
    )
end
