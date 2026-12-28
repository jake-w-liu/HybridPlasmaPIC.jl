include("verify.jl")
include(joinpath("src", "validation", "49_reaction_statistics", "run.jl"))
@time stats = case_49_reaction_statistics(@__DIR__)
@show length(stats)
@show stats[1]
@show Sys.maxrss()
@assert length(stats) == 64 && all(s -> s.status == "pass", stats)
