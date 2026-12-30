# Re-evaluate the measured observations with the current reference.
# Run with the checkout as the working directory.
module AnnulusGasReview
using Test
@assert VERSION >= v"1.13"
include(joinpath(pwd(), "validation", "44_toroidal_annulus_walls", "run.jl"))

@testset "Rotating gas observations" begin
    name = "44_toroidal_annulus_walls"
    hosted = joinpath(pwd(), "validation", name, "run_02a7ddb0", "checks.tsv")
    rows = readlines(joinpath(@__DIR__, name * ".csv"))[2:end]
    @test length(rows) == 19
    @test replace.(rows, ',' => '\t') == filter(s -> startswith(s, "gas_"), readlines(hosted))
    observations = Dict()
    for line in rows
        key, actual, target, kind, error, bound, status = split(line, ',')
        observations[key] = parse(Float64, actual)
        @test status == "pass"
        @test parse(Float64, error) <= parse(Float64, bound)
    end
    profile(q) = [observations["gas_$(q)_$i"] for i = 1:6]
    result = (;
        shares = profile("share"),
        speeds = profile("speed"),
        temperatures = profile("temperature"),
        field = observations["gas_field"],
    )
    updated = _annulus_gas_rows(_ANNULUS_GAS, result)
    @test length(updated) == 19
    for ((key, measured, expected, kind, error, tolerance), prior) in zip(updated, rows)
        columns = split(prior, ',')
        @test key == columns[1] && kind == columns[4] && measured == observations[key]
        @test tolerance == parse(Float64, columns[6])
        @test error <= tolerance
        println(join((key, measured, expected, kind, error, tolerance), ','))
    end
end
end
