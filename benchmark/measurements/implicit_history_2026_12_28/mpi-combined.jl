history_args = copy(ARGS)
empty!(ARGS)
append!(ARGS, ["mpi", "final", "suite"])
include("run.jl")
empty!(ARGS)
append!(ARGS, history_args)
module MPIHistory
include("mpi-hist.jl")
include("damaged-mpi.jl")
end
empty!(ARGS)
module Wave
include(joinpath(pwd(), "benchmark", "pencil_implicit_wave.jl"))
end
module Refinement
include(joinpath(pwd(), "benchmark", "pencil_implicit_refinement.jl"))
end
Randomized.include(joinpath(@__DIR__, "dynamic.jl"))
