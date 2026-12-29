using HybridPlasmaPIC, Test
import MPI
@assert !MPI.Initialized()
@assert first(ARGS) in ("before", "after")
module SplitProbe
include("probe.jl")
end
module PublicProbe
include("public.jl")
end
if first(ARGS) == "after"
    Base.include(@__MODULE__, "jcheck.jl")
end
