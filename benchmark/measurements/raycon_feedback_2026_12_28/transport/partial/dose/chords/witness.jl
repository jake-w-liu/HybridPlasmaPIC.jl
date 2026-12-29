@assert only(ARGS) in ("before", "after")
module Location
include("check.jl")
end
if only(ARGS) == "after"
    Base.include(@__MODULE__, "continued.jl")
end
