empty!(ARGS)
append!(ARGS, ["check", "1"])
include("history.jl")
include("science.jl")
