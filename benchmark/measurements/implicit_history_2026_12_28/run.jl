module Energy
include("energy.jl")
end
module Randomized
include("random.jl")
end
if "mpi" in ARGS
    if "suite" in ARGS
        empty!(ARGS)
        append!(ARGS, ["mpi90", "mpi/pencil_implicit_empic"])
        include("suite.jl")
    end
else
    @eval module ReplayCases
    include("replay.jl")
    end
end
