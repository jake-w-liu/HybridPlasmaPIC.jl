module ReactionStatisticsTests
using Random, Statistics, Test
include(joinpath(@__DIR__, "..", "49_reaction_statistics", "run.jl"))

@testset "The rate equations agree with a separate program" begin
    # SciPy integrated the avalanche with a relative tolerance of 1e-12, and mpmath the reactions
    # with a warm gas over the velocities of the targets along and across the electron.
    populations = _ladder_populations(4.5, 1, 1, 3, (1 / 4, 1))
    first_time = [0.1976082958, 0.3531454008, 0.2812279661, 0.1282459923, 0.0397723450]
    last_time = [0.0337004090, 0.1405054140, 0.2643612505, 0.2905660627, 0.2708668638]
    @test populations ≈ [[first_time; 1.5405713102] [last_time; 0.3756064417]] atol = 2e-10
    # A level with exactly the binding energy is the last one.
    @test size(_ladder_populations(4.0, 1, 1, 3, (1,)), 1) == 5
    for (speed, probability, target) in (
        (1 / 4, 0.137682891835, -0.0350155151194),
        (3 / 4, 0.266818627479, -0.0875116764355),
        (1, 0.358737896643, -0.0936424968995),
        (3 / 2, 0.5275782625, -0.0705149564291),
        (3, 0.77937575138, -0.026785625021),
    )
        reactions = _warm_reactions(speed, 1 / 2, 1 / 2, 1 / 2)
        @test reactions.probability ≈ probability atol = 1e-10
        @test reactions.target ≈ target atol = 1e-10
    end
    areas = [0, 0.5, 0.75, 1, 0.625, 0.25, 0.25]
    @test _reaction_area.([0.2, 0.25, 0.625, 1, 2.5, 4, 9]) ≈ areas
end

@testset "The checks measure errors in units of the expected ones" begin
    miss(row) = row[5]
    @test miss(_mean_row("mean", [1.0, 3.0], 2.5; deviation = 1)) ≈ 0.5 * sqrt(2)
    @test miss(_share_row("share", [true, true, true, false], 0.5)) == 1
    @test miss(_exact_row("exact", 3, 1)) == 2
    @test miss(_evolution_row("evolution", 1.5, 2)) == 0.25
    axis(c) = [1.0 * (c == a) * sign for a = 1:3 for sign in (-1, 1)]
    # Six directions along the axes have the moments of random ones, but the same direction n
    # times has not.
    @test miss(_isotropy_row("axes", axis.(1:3))) <= 1e-12
    n = 180
    @test miss(_isotropy_row("one", [ones(n), zeros(n), zeros(n)])) ≈ 2n / 3 / sqrt(4n / 45)
    random = randn(Xoshiro(1), 3, 10_000)
    random ./= sqrt.(sum(abs2, random; dims = 1))
    @test 0.5 < miss(_isotropy_row("random", collect(eachrow(random)))) < 4.5
end

@testset "The case compares and writes all parts" begin
    # Few electrons and long steps, so only the exact checks must hold.
    setting = (
        beam = 256,
        avalanche = (electrons = 256, step = 1 / 32, times = (1 / 4, 1)),
        cooling = (electrons = 256, step = 1 / 8, times = (1,)),
        equilibrium = (electrons = 256, step = 1 / 4, time = 1),
        recombination = (electrons = 256, cells = 8, step = 1 / 8, times = (1,)),
    )
    mktempdir() do directory
        results = case_49_reaction_statistics(directory; setting)
        @test length(results) == 2 * 7 + 7 + 10 + 2 + 1 + 3 + 3 + (2 * 6 + 3)
        @test allunique(result.metric for result in results)
        exact = filter(result -> result.tolerance == 0, results)
        @test length(exact) == 2 * 2 + 1 + 2 + 3 && all(result -> result.error == 0, exact)
        # Single batches have no other errors than those of the numbers of electrons.
        batches = filter(result -> result.error_kind == "standard_errors", results)
        @test all(result -> result.error <= 6, batches)
        @test readdir(directory) == ["49_reaction_statistics.csv"]
    end
end
end
