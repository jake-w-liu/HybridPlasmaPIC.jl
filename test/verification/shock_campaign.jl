# Restart, comparison and repetition of shock runs in three dimensions.
using HybridPlasmaPIC, Serialization, Test, Main.TestSupport

const H = HybridPlasmaPIC
const SMALL = (nx = 8, ny = 2, nz = 3, Lx = 8.0, Ly = 1.0, Lz = 1.5, nppc = 3)

@testset "A production run restarts bit for bit" begin
    grid = (nx = 24, ny = 4, nz = 4, Lx = 30.0, Ly = 5.0, Lz = 5.0, nppc = 6)
    result = production_3d_case(; nsteps_pre = 60, nsteps_post = 40, dt = 0.04, grid...)
    @test result.pass && result.restart_bitmatch
    direct = run_perp_shock3d(; MA = 4, nsteps = 100, dt = 0.04, grid...)
    names = (:n2, :frozen_ratio, :maxdivB)
    @test result[names] == direct[names]
    # The restart also works before a shock exists, but such a run is no success.
    start = production_3d_case(; nsteps_pre = 0, nsteps_post = 1, SMALL...)
    @test start.restart_bitmatch
    @test start.pass == (start.n2 > 1.5)
    check_inputs(
        "nsteps_pre must be non-negative" => () -> production_3d_case(; nsteps_pre = -1),
        "nsteps_post must be non-negative" => () -> production_3d_case(; nsteps_post = -1),
        "MA must be finite and positive" => () -> production_3d_case(; MA = 0),
    )
end

@testset "A saved shock is complete, and other files are refused" begin
    sh, ps = H._load_shock3d(; MA = 3, SMALL...)
    in_directory() do directory
        path = joinpath(directory, "state")
        @test checkpoint_shock3d(path, sh, ps) == path
        restored = restore_shock3d(path)
        @test isempty(differences(contents(restored...), contents(sh, ps)))
        @test H._shock3d_restart_bitmatch(sh, ps, restored...)
        # The comparison notices the last bit of any array.
        for a in (restored[1].E[2], restored[2].v[3])
            value, a[end] = a[end], nextfloat(a[end])
            @test !H._shock3d_restart_bitmatch(sh, ps, restored...)
            a[end] = value
        end
        sh.E[2][end] = 0.0
        restored[1].E[2][end] = -0.0
        @test !H._shock3d_restart_bitmatch(sh, ps, restored...)
        file(content) = () -> (serialize(path, content); restore_shock3d(path))
        check_inputs(
            "does not contain a checkpoint tuple" => file([sh, ps]),
            "must have exactly 2 entries, got 3" => file((sh, ps, 1)),
            "entry 1 must be a PerpShock3D" => file((1, ps)),
            "entry 2 must be a 3-D ParticleSet" => file((sh, ParticleSet{2,Float64}(1))),
        )
    end
end

@testset "Invalid shock states cannot replace a usable checkpoint or enter through restore" begin
    sh, ps = H._load_shock3d(; MA = 3, SMALL...)
    in_directory() do directory
        path, bad = joinpath(directory, "state"), joinpath(directory, "invalid")
        checkpoint_shock3d(path, sh, ps)
        saved = read(path)
        # Bypass the writer for the second check to exercise old raw files.
        function reject(s, p)
            @test_throws ArgumentError checkpoint_shock3d(path, s, p)
            @test read(path) == saved
            serialize(bad, (s, p))
            @test_throws ArgumentError restore_shock3d(bad)
        end
        reject(sh, ParticleSet{3,Float32}(0))
        shortened = deepcopy(ps)
        pop!(shortened.v[2])
        reject(sh, shortened)
        aliased = deepcopy(ps)
        aliased.v = (aliased.v[1], aliased.v[1], aliased.v[3])
        reject(sh, aliased)
        for a in (ps.x[1], ps.weight, sh.B[3], sh.sbp.H)
            saved_value, a[1] = a[1], NaN
            reject(sh, ps)
            a[1] = saved_value
        end
        sh.dy *= 2
        reject(sh, ps)
        @test step_shock3d!(restore_shock3d(path)..., 0.01) isa PerpShock3D
    end
end

@testset "A campaign averages over its seeds" begin
    options = (; SMALL..., nsteps = 2)
    run(MA, seed) = run_perp_shock3d(; MA, seed, options...)
    results = shock_campaign_3d(; MAs = (3.0, 5.0), seeds = (1, 4), options...)
    @test map(result -> result.MA, results) == [3, 5]
    for result in results
        a, b = run(result.MA, 1), run(result.MA, 4)
        @test result.n2_mean ≈ (a.n2 + b.n2) / 2
        @test result.n2_std ≈ abs(a.n2 - b.n2) / sqrt(2)
        @test result.frozen_mean ≈ (a.frozen_ratio + b.frozen_ratio) / 2
        @test result.robust == (result.n2_std < 0.15 * result.n2_mean)
    end
    single = only(shock_campaign_3d(; MAs = 3.0, seeds = 1, options...))
    @test (single.n2_mean, single.n2_std, single.robust) == (run(3.0, 1).n2, 0, true)
    @test_throws "seeds must be non-empty" shock_campaign_3d(; seeds = ())
end

@testset "The comparison runs both models with the same plasma" begin
    plasma = (MA = 2.5, Te = 0.2, vthi = 0.3, η = 0.05)
    oned_kwargs, threed_kwargs = (N = 64, Lx = 30.0, nsteps = 2, nppc = 4), (; SMALL..., nsteps = 2)
    result = compare_dims_shock(; plasma..., oned_kwargs, threed_kwargs)
    line = run_perp_shock(; plasma..., oned_kwargs...)
    box = run_perp_shock3d(; plasma..., threed_kwargs...)
    @test isequal(result.oned, line)
    @test (result.threed.n2, result.threed.xf) == (box.n2, box.xf)
    @test result.frozen_consistent == all(run -> abs(run.frozen_ratio - 1) < 0.08, (line, box))
    @test result.both_compress == all(run -> run.n2 > 1.5, (line, box))
end
