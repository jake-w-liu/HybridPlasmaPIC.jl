module PreisserShockTests
using Test
include(joinpath(@__DIR__, "..", "42_preisser2020_oblique_shock", "run.jl"))
include(joinpath(@__DIR__, "..", "42_preisser2020_oblique_shock", "reference_windows.jl"))
include(joinpath(@__DIR__, "..", "42_preisser2020_oblique_shock", "aligned_strips.jl"))
include(joinpath(@__DIR__, "..", "46_oblique_shock_mesh", "run.jl"))

# A front with the speed 3/2 that starts at x = 1. The field rises from 1 to 3 within one cell and
# has a peak of 4 behind it. Both densities follow the field.
const NODES = collect(0:0.5:80)
function snapshot(time; speed = 3 / 2)
    front = 1 + speed * time
    B = map(x -> x > front + 0.25 ? 1.0 : x > front - 1.75 ? 4.0 : 3.0, NODES)
    return (; time, x = NODES, B, protons = 2 .* B, helium = B ./ 100)
end
synthetic(; changes...) = _oblique_means([snapshot(t; changes...) for t in _OBLIQUE_TIMES])

@testset "The mean profiles of a moving front" begin
    means = synthetic()
    # The front is the middle between 1 and 4 on a line between two nodes, which adds up to half of
    # a cell to its place and nothing to its mean speed.
    @test means.speed ≈ 3 / 2 atol = 0.05
    @test means.scatter <= 0.25
    @test (means.behind, means.peak) == (3, 4)
    @test means.profiles.B[[1, end]] == [3, 1]
    @test means.profiles.protons ≈ 2 .* means.profiles.B rtol = 1e-14
    # A tenth of the rise in every place, and a tenth of the largest value.
    (; B, helium) = means.profiles
    @test _oblique_difference(:B, B .+ 0.2, B) ≈ 0.1 rtol = 1e-12
    @test _oblique_difference(:helium, helium .+ maximum(helium) / 10, helium) ≈ 0.1 rtol = 1e-12
    @test_throws "reference scale" _oblique_difference(:B, B, reverse(B))
    @test_throws "reference scale" _oblique_difference(:helium, helium, zero(helium))
    @test_throws DimensionMismatch _oblique_difference(:B, B[1:1], B)
    partial = (; means..., profiles = (; B, helium))
    @test_throws "missing protons" _oblique_rows("incomplete", means, partial)
    @test_throws "leaves the box" synthetic(; speed = 1.9)
end

@testset "One rounding for each scalar mean, independent of the reduction order" begin
    # Small contributions survive on either side of a single compression.
    samples = [2.0; fill(eps(1.0), 80)]
    expected = (2.0 + 80eps(1.0)) / 81
    for data in (samples, reverse(samples), circshift(samples, 25))
        @test _oblique_scalar_mean(data) == expected
    end
    @test _oblique_scalar_mean(fill(floatmax(Float64), 41)) == floatmax(Float64)
    @test _oblique_scalar_mean([2.0, nextfloat(2.0)]) == 2.0
    @test_throws ArgumentError _oblique_scalar_mean(Float64[])
    @test_throws ArgumentError _oblique_scalar_mean([0.0, Inf])
    @test_throws ArgumentError _oblique_scalar_mean([0.0, NaN])
end

@testset "The comparison window includes both boundary nodes" begin
    # With the coordinate itself as the field, interpolation must recover each target.
    for front in (15.0, 75.0)
        @test _oblique_window(NODES, NODES, front) == front .+ _OBLIQUE_WINDOW
    end
    @test_throws "leaves the box" _oblique_window(NODES, NODES, prevfloat(15.0))
    @test_throws "leaves the box" _oblique_window(NODES, NODES, nextfloat(75.0))
    @test_throws DimensionMismatch _oblique_window(NODES, NODES[1:end-1], 75.0)
end

@testset "One late density profile has its own front and no inferred speed" begin
    history = [snapshot(t) for t in _OBLIQUE_TIMES]
    late = snapshot(45.0)
    @test_throws "distinct times" _oblique_means([late])
    @test_throws "distinct times" _oblique_means([late, late])
    @test_throws "distinct times" _oblique_means([history[1], history[2], history[2]])
    @test_throws "must follow" _oblique_published_means((; history, late = last(history)))
    @test_throws "field compression" _oblique_front((; late..., B = ones(length(NODES))))
    result = _oblique_published_means((; history, late))
    @test result.speed == synthetic().speed
    @test result.profiles.protons[[1, end]] == [6, 2]
    @test result.profiles.helium[[1, end]] == [0.03, 0.01]
end

@testset "Only the published files are read" begin
    @test _preisser_row.((0.0, 157.5, 160.0, 247.5)) == (1, 64, 65, 100)
    for time in (-2.5, 1.0, 250.0, Inf, NaN)
        @test_throws "no published profile" _preisser_row(time)
    end
    mktempdir() do dir
        @test_throws "offline mode" _preisser_maps(1, dir; offline = true)
        @test_throws "offline mode" _preisser_file(:Fig6_65deg_1perc, dir; offline = true)
        @test isempty(readdir(dir))
        write(joinpath(dir, "Fig6_65deg_1perc.h5"), "another map")
        @test_throws "does not have the SHA-256" _preisser_file(
            :Fig6_65deg_1perc,
            dir;
            offline = true,
        )
        write(joinpath(dir, "Fig1_65deg_1perc_Bavg_y.h5"), "another file")
        @test_throws "does not have the SHA-256" _preisser_shock(1, _OBLIQUE_TIMES, dir)
        @test_throws "does not have the SHA-256" _preisser_maps(1, dir; offline = true)
    end
end

@testset "A rippled magnetic front aligns the two density profiles of each strip" begin
    # Each front is midway between nodes. Their mean profile has its
    # midpoint on the intervening node. The fourth pair wraps onto the first.
    a = ifelse.(NODES .<= 25, 3.0, 1.0)
    b = ifelse.(NODES .<= 25.5, 3.0, 1.0)
    B = hcat(a, a, b, b)
    maps = (; x = NODES, late = 25, B, protons = 2B, helium = B ./ 16, published = (a + b) / 2)
    (; results, reference_front) = _preisser_aligned_strips(maps, 2)
    @test reference_front == 25.5
    @test [r.local_front for r in results] == [25.25, 25.5, 25.75, 25.5]
    @test all(r -> all(iszero, r.aligned), results)
    @test all(>(0), results[1].fixed)
    @test all(iszero, results[4].fixed)
    @test all(r -> all(iszero, r.fixed), _preisser_aligned_strips(maps, 4).results)
    @test_throws "Figure 6 mean" _preisser_aligned_strips((; maps..., B = reverse(B; dims = 1)), 2)
    @test_throws DimensionMismatch _preisser_aligned_strips((; maps..., protons = B[:, 1:2]), 2)
    @test_throws ArgumentError _preisser_aligned_strips(maps, 0)
    @test_throws ArgumentError _preisser_aligned_strips(maps, 5)
end

@testset "A fixed density front and periodic transverse strips" begin
    # Density rises by one at the front. Four transverse rows add offsets
    # with zero mean. The fourth pair wraps around to the first row.
    offsets = [0, 1, 3, -4] ./ 8
    density = ifelse.(NODES .<= 25, 2, 1) .+ offsets'
    strips(ion, cells) = _preisser_strip_errors(ion, NODES, density, 25.25, cells)
    @test strips(:protons, 2) == [1, 4, 1, 4] ./ 16
    @test strips(:helium, 2) == [1, 4, 1, 4] ./ 32
    @test all(iszero, strips(:protons, 4))
    @test_throws ArgumentError strips(:helium, 0)
    @test_throws ArgumentError strips(:protons, 5)
end

@testset "The late magnetic window follows the density observation" begin
    # Double the field rise after the first nine output times. Recentring
    # at each time leaves the speed unchanged.
    B = stack(0:2.5:65) do t
        values = snapshot(t; speed = 1).B
        t > 40 ? 2 .* values .- 1 : values
    end
    windows = _preisser_field_windows((; x = NODES, B, late = 55))
    @test windows.late_times == 45:2.5:65
    @test windows.early.speed ≈ windows.late.speed ≈ 1
    @test (windows.early.peak, windows.late.peak) == (4, 7)
    @test windows.late.profiles.B == 2 .* windows.early.profiles.B .- 1
    rise = windows.early.profiles.B .- 1
    @test windows.gap ≈ sqrt(sum(abs2, rise) / length(rise)) / 2
end

@testset "Runs match the requested mesh, times and species" begin
    # A rounded cell count would rescale the initial density. At 25 steps per unit time,
    # the second sample would be taken after 562 or 563 steps, neither at t = 22.5.
    @test_throws "square cells" _oblique_shock_model((; _OBLIQUE_BASE..., width = 16.2), 1)
    @test_throws "output time" _oblique_shock_model((; _OBLIQUE_BASE..., steps = 25), 1)
    mktempdir() do dir
        runs = (base = _OBLIQUE_BASE, ten_percent = _OBLIQUE_BASE)
        @test_throws "He++ fraction" case_42_preisser2020_oblique_shock(
            dir;
            runs,
            reference = _ -> error("unexpected reference read"),
        )
    end
end

@testset "Each refinement keeps the base mixture" begin
    mktempdir() do dir
        reference = _ -> error("unexpected reference read")
        base = _OBLIQUE_RUNS.ten_percent
        mesh = _OBLIQUE_RUNS.mesh
        @test_throws "same He++ fraction" case_46_oblique_shock_mesh(
            dir;
            runs = (; base, mesh),
            reference,
        )
        @test_throws "needs a base run" case_46_oblique_shock_mesh(dir; runs = (; mesh), reference)
        nominal = _OBLIQUE_RUNS[(:base, :steps, :width, :ten_percent)]
        @test_throws "missing published run base" case_42_preisser2020_oblique_shock(
            dir;
            runs = nominal[(:steps, :width, :ten_percent)],
            reference,
        )
        @test_throws "missing published run mesh" case_46_oblique_shock_mesh(
            dir;
            runs = (; base = nominal.base),
            reference,
        )
        for name in (:steps, :width)
            altered = (; nominal[name]..., fraction = 0.10)
            runs = merge(nominal, NamedTuple{(name,)}((altered,)))
            @test_throws "same He++ fraction" case_42_preisser2020_oblique_shock(
                dir;
                runs,
                reference,
            )
        end
        @test isempty(readdir(dir))
    end
end

@testset "The pressure comparison changes only the electron force" begin
    setting = (; _OBLIQUE_BASE..., cell = 1.0, width = 2.0, protons = 16, helium = 4, steps = 26)
    default, seeds = _oblique_shock_model(setting, 1)
    alternate, other = _oblique_shock_model(setting, 1; pressure_force = :enthalpy_gradient)
    @test default.work.hall.pressure_force === :pressure_gradient
    @test alternate.work.hall.pressure_force === :enthalpy_gradient
    for (p, q) in zip(seeds, other)
        @test isequal((p.x, p.v, p.weight, p.tag, p.id), (q.x, q.v, q.weight, q.tag, q.id))
    end
    @test_throws "unknown oblique shock pressure force" case_46_oblique_shock_mesh(
        "unused";
        pressure_force = :unknown,
        reference = _ -> error("unexpected reference read"),
    )
end

@testset "A coarse run completes every check" begin
    # Far too coarse and noisy for the limits, so only the form of the result is tested.
    coarse = (cell = 1.0, width = 2.0, protons = 16, helium = 4, steps = 26)
    # The names of the runs, those with a published counterpart and the number of refinements.
    for (id, run_case, names, published, refinements) in (
        (
            "42_preisser2020_oblique_shock",
            case_42_preisser2020_oblique_shock,
            (:base, :steps, :width, :ten_percent),
            2,
            2,
        ),
        ("46_oblique_shock_mesh", case_46_oblique_shock_mesh, (:base, :mesh), 1, 1),
    )
        runs = map(setting -> merge(setting, coarse), _OBLIQUE_RUNS[names])
        mktempdir() do dir
            checks = run_case(dir; runs, reference = _ -> synthetic(), progress = devnull)
            # Each comparison has three scalars and three profiles.
            @test length(checks) == 6 * (published + refinements)
            @test allunique(check.metric for check in checks)
            @test all(check -> isfinite(check.error), checks)
            # Equal settings with the same seed give equal results.
            own = filter(check -> !startswith(check.metric, "published"), checks)
            @test length(own) == 6 * refinements
            @test all(check -> iszero(check.error), own)
            @test all(check -> check.reference_kind == "self_convergence", own)
            external = filter(check -> startswith(check.metric, "published"), checks)
            @test all(check -> check.reference_kind == "published_simulation_data", external)
            @test all(isfile(joinpath(dir, id * ending)) for ending in (".csv", "_profiles.csv"))
            alt = run_case(
                dir;
                runs,
                reference = _ -> synthetic(),
                progress = devnull,
                pressure_force = :enthalpy_gradient,
            )
            @test all(c -> c.id == id * "_enthalpy", alt)
            signature(c) = (c.metric, c.error_kind, c.tolerance, c.reference_kind)
            @test signature.(checks) == signature.(alt)
            @test all(c -> isfinite(c.error), alt)
            @test all(c -> startswith(c.metric, "published") || iszero(c.error), alt)
            @test all(
                isfile(joinpath(dir, id * "_enthalpy" * ending)) for
                ending in (".csv", "_profiles.csv")
            )
        end
    end
end
end
