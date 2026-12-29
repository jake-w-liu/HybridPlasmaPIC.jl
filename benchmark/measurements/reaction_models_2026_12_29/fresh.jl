using HybridPlasmaPIC, Test
module JustRestored
include(joinpath(pwd(), "benchmark/ionizing_electrostatic.jl"))
end
empty!(ARGS)
module EMPICStudy
include(joinpath(pwd(), "benchmark/measurements/reaction_growth_2026_12_28/paired.jl"))
end
module CompoundStudy
include(joinpath(pwd(), "benchmark/measurements/reaction_growth_2026_12_28/science.jl"))
end
