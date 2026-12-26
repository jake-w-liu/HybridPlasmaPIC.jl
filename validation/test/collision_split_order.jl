module CollisionSplitOrderTests
using Random, Test
include(joinpath(@__DIR__, "..", "48_collision_split_order", "run.jl"))

const FAMILIES = keys(_SPLIT_FAMILIES)
quiet(; changes...) = (; _SPLIT_SETTING..., per_cell = 1, seeds = 2, changes...)

@testset "The references of the waves agree with a separate program" begin
    # SciPy integrated the same waves from the equations of motion of every cell, without a wave
    # ansatz, with a relative tolerance of 1e-11.
    electromagnetic = [0.4312438143, 0.1295750864]
    known = (;
        electrostatic = [0.6312938263, 0.0764640340],
        electromagnetic,
        coupled = electromagnetic,
        hybrid = [-0.0974852640 + 0.1555293234im, -0.0947345445 - 0.0799415806im],
    )
    for family in FAMILIES
        k = _SPLIT_FAMILIES[family].k
        reference = _split_reference(family, k, 2π / k / 4, 0.5, (2, 8))
        @test reference ≈ known[family] atol = 1e-8
    end
end

@testset "Every model follows its wave without collisions, $family" for family in FAMILIES
    # Particles that never collide have no noise, so one in each cell is enough.
    k, setting = _SPLIT_FAMILIES[family].k, quiet(; rate = 0)
    reference = _split_reference(family, k, 2π / k / 4, 0, setting.times)
    for name in (:two_sided, :unequal)
        run = _SPLIT_RUNS[name]
        errors = map((1 / 4, 1 / 8)) do step
            history = _split_history(family, run, setting, step, 1)
            sqrt(sum(abs2, history .- reference) / sum(abs2, reference))
        end
        @test errors[2] < _SPLIT_FAMILIES[family].error
        @test log2(errors[1] / errors[2]) ≈ 2 atol = 0.2
    end
end

@testset "The direct Boris comparison retains all original physical settings" begin
    selection = _split_selection("hybrid-boris")
    @test selection.families == (:hybrid,) && selection.laws === nothing
    @test selection.setting[keys(_SPLIT_SETTING)] == _SPLIT_SETTING
    for run in _SPLIT_RUNS
        setting = quiet(; hybrid_split = selection.setting.hybrid_split)
        st, ions = _split_model(:hybrid, run, setting, minimum(run.steps), 1)
        @test st.split === (run.two_sided ? :coulomb_boris_coulomb : :field_then_coulomb)
        _split_step!(:hybrid, st, ions, minimum(run.steps))
        @test isfinite(_split_amplitude(:hybrid, st))
    end
end

@testset "The noise of the seeds adds nothing to the error" begin
    rng, reference = Xoshiro(1), [1.0, 2im]
    noise(count) = randn(rng, ComplexF64, 2, count)
    squares = [_split_square(1.1 .* reference .+ noise(4), reference) for _ = 1:20_000]
    @test mean(squares) ≈ 0.01 atol = 4 * std(squares) / sqrt(20_000)
    # The error is 10%. The jackknife knows the uncertainty of its logarithm.
    sample() = 1.1 .* reference .+ noise(16) ./ 50
    logarithms = [_split_logarithmic_error(sample(), reference) for _ = 1:2000]
    values, variances = first.(logarithms), last.(logarithms)
    @test mean(values) ≈ log2(0.1) atol = 0.01
    @test sqrt(mean(variances)) ≈ std(values) rtol = 0.1
    @test isnan(first(_split_logarithmic_error([1.0 -1.0], [0.0 + eps()])))
end

@testset "The case compares and writes all runs" begin
    laws = (; _LAW_SETTING..., helium = 64, seeds = 2, steps = (0.4, 0.2), time = 0.8)
    _, ions = _law_ions(laws, Xoshiro(1))
    @test allequal([ions[1].weight; ions[2].weight]) && sum(ions[2].weight) / 2 ≈ 0.1
    for (ps, temperature) in zip(ions, laws.temperatures), v in ps.v
        @test ps.m * sum(abs2, v) / length(v) ≈ temperature rtol = 1e-12
        @test sum(v) ≈ 0 atol = 1e-10
    end
    # The leave-one-out estimates need at least two remaining seeds.
    setting = quiet(; per_cell = 32, times = 2:2:2, seeds = 3)
    mktempdir() do directory
        results = case_48_collision_split_order(directory; setting, laws)
        # Orders and uncertainties of 15 runs, errors of 8, two ratios and one error of the laws.
        @test length(results) == 41
        files = "48_collision_split_order" .* [".csv", "_errors.csv"]
        @test sort(readdir(directory)) == files
        # The header, all steps of the waves and all steps of both laws.
        @test countlines(joinpath(directory, files[2])) == 1 + 41 + 4

        # Splitting the hosted jobs must preserve the global seed numbers and every statistic.
        parts = (string.(FAMILIES)..., "relaxation")
        for part in parts
            options = (; setting, laws, _split_selection(part)...)
            case_48_collision_split_order(joinpath(directory, part); options...)
        end
        for file in files
            full = readlines(joinpath(directory, file))
            combined = String[]
            for part in parts
                lines = readlines(joinpath(directory, part, file))
                @test first(lines) == first(full)
                append!(combined, lines[2:end])
            end
            @test combined == full[2:end]
        end
        # A direct-kick run must never fill an absent joined-kick row.
        direct = (; setting..., hybrid_split = :coulomb_boris_coulomb)
        direct_dir = joinpath(directory, "hybrid-boris")
        other = case_48_collision_split_order(
            direct_dir;
            setting = direct,
            families = (:hybrid,),
            laws = nothing,
        )
        @test all(row -> startswith(row.metric, "hybrid_boris_"), other)
        @test isdisjoint((row.metric for row in results), (row.metric for row in other))
        errors = readlines(joinpath(direct_dir, files[2]))[2:end]
        @test length(errors) == 11
        @test all(startswith("hybrid_boris,"), errors)
        @test_throws ArgumentError _split_case("unknown")
        @test_throws ArgumentError case_48_collision_split_order(
            directory;
            families = (),
            laws = nothing,
        )
    end
end
end
