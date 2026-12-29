module ColdChecks
include("cold_full.jl")
end
module AdditionalChecks
include("extra.jl")
end
append!(
    ARGS,
    [
        "particles/collisions",
        "particles/ionization_bounds",
        "integrators/ionizing_",
        "models/paired_empic",
    ],
)
include(joinpath(pwd(), "test", "runtests.jl"))
@show Sys.maxrss()
