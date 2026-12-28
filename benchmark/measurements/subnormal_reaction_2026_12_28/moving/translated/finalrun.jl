include("check.jl")
module TestCase49
include("case49_check.jl")
end
include("fullcost.jl")
append!(
    ARGS,
    [
        "particles/collisions",
        "particles/ionization_bounds",
        "integrators/ionizing_",
        "models/paired_empic",
    ],
)
include(joinpath(pwd(), "test/runtests.jl"))
@show Sys.maxrss()
