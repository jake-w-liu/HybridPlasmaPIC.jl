# Use the directory containing the four pairs of stress CSV files.
using HybridPlasmaPIC, Test
include(joinpath(pkgdir(HybridPlasmaPIC), "test", "support", "TestSupport.jl"))
const destination = abspath(only(ARGS))
const saved_args = copy(ARGS)
try
    @testset "Independent beam and pulse checks" begin
        for name in ("storage", "review", "histories", "atlas")
            @testset "$name" begin
                empty!(ARGS)
                name == "review" && push!(ARGS, destination)
                name == "atlas" && push!(ARGS, joinpath(destination, "atlas.csv"))
                sandbox = @eval(Main, module $(Symbol("suite_", name)) end)
                @time Base.include(sandbox, joinpath(@__DIR__, name * ".jl"))
                flush(stdout)
            end
        end
    end
finally
    append!(empty!(ARGS), saved_args)
end
