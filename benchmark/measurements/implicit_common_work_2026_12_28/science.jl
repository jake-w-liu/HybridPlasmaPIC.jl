empty!(ARGS)
append!(ARGS, ["candidate", "mpi/pencil_implicit_empic"])
include("driver.jl")
empty!(ARGS)
module Wave
include(joinpath(pwd(), "benchmark/pencil_implicit_wave.jl"))
end
module Refinement
include(joinpath(pwd(), "benchmark/pencil_implicit_refinement.jl"))
end
push!(ARGS, "mpi")
module Randomized
include(joinpath(pwd(), "benchmark/measurements/implicit_history_2026_12_28/random.jl"))
include(joinpath(pwd(), "benchmark/measurements/implicit_history_2026_12_28/dynamic.jl"))
end
