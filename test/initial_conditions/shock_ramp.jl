# A shock that starts from a smooth ramp, and scans over the ramp width and the box length.
using HybridPlasmaPIC, Random, Test, Main.TestSupport

@testset "The ramp gives the field and the weights a tanh profile" begin
    sh, ps = PerpShock(9, 4.0; B0 = 2.0), ParticleSet{1,Float64}(5)
    fill!(ps.v[1], 0.5)
    ps.tag .= 7
    @test initial_ramp!(sh, ps, 1.5, 0.4, 1.2, 3.0, 2.0, 5.0; rng = Xoshiro(2)) === sh
    # The first value belongs to x far above the ramp, the second one to x far below it.
    ramp(x, above, below) = above + (below - above) / (1 + exp(2 * (x - 1.5) / 0.4))
    @test sh.Bz ≈ ramp.(0:0.5:4, 2, 5) rtol = 8eps()
    rng = Xoshiro(2)
    @test ps.x[1] == [4 * rand(rng) for _ = 1:5]
    @test ps.weight ≈ ramp.(ps.x[1], 1.2, 3) .* 4 ./ 5 rtol = 8eps()
    @test ps.id == 1:5
    @test all(iszero, ps.tag)
    @test all(==(0.5), ps.v[1])
    # The moments and the electric field belong to the new ions.
    @test sum(sh.n .* sh.s.H) ≈ sum(ps.weight)
    @test sum(sh.n .* sh.ux .* sh.s.H) ≈ sum(ps.weight) / 2
    @test sh.Ey ≈ sh.ux .* sh.Bz .- 0.01 .* sh.DBz
    empty = ParticleSet{1,Float64}(0)
    check_inputs(
        "ramp width must be > 0" => () -> initial_ramp!(sh, ps, 1, 0, 1, 1, 1, 1),
        "particle set must be non-empty" => () -> initial_ramp!(sh, empty, 1, 1, 1, 1, 1, 1),
    )
end

@testset "The width of a resting ramp follows the initial width" begin
    options = (N = 121, Lx = 60.0, nppc = 100, n2 = 2.0, B2 = 2.0, vthi = 0.1)
    start = ramp_width_scan(; widths = (3.0, 6.0), nsteps = 0, options...)
    for (result, width) in zip(start, (3.0, 6.0))
        @test result.width0 == width
        # The steepest slope of a tanh ramp is its height over twice its width. The two
        # smoothing passes and the finite spacing of 0.5 flatten it by a few percent.
        @test result.width_measured ≈ 2width rtol = 0.05
        @test result.xf ≈ 30 atol = 0.5
        # The mean of about 5000 ions in the slab.
        @test result.n2_meas ≈ 2 rtol = 0.05
        @test result.Bz_jump ≈ 1 rtol = 1e-3
    end
    moved = only(ramp_width_scan(; widths = 3.0, nsteps = 2, options...))
    @test moved.Bz_jump != start[1].Bz_jump
    @test only(ramp_width_scan(; widths = 3.0, nsteps = 2, options...)) == moved
    @test_throws "nsteps must be non-negative" ramp_width_scan(; widths = 1, nsteps = -1)
end

@testset "A longer box keeps the spacing" begin
    options = (MA = 3.0, nsteps = 2, nppc = 2)
    scan(; change...) = box_length_scan(; Lxs = (30.0, 60.0), N0 = 100, Lx0 = 40.0, change...)
    results = scan(; options...)
    @test map(result -> (result.Lx, result.N), results) == [(30, 75), (60, 150)]
    single = run_perp_shock(; N = 150, Lx = 60.0, options...)
    @test isequal(results[2][(:n2, :Bz2, :Vs)], single[(:n2, :Bz2, :Vs)])
    # A coarse grid gets at least 64 nodes.
    @test only(scan(; Lxs = 10.0, nsteps = 0, nppc = 1)).N == 64
    check_inputs(
        "N0 must be positive" => () -> scan(; N0 = 0),
        "Lx0 must be finite and positive" => () -> scan(; Lx0 = 0),
        "Lx0 must be finite and positive" => () -> scan(; Lx0 = Inf),
        "Lxs[1] must be finite and positive" => () -> scan(; Lxs = 0),
        "scaled node count for Lxs[1] must be finite" => () -> scan(; Lxs = 1e300, Lx0 = 1e-300),
        "scaled node count for Lxs[1] must fit in Int" => () -> scan(; Lxs = 1e30),
    )
end
