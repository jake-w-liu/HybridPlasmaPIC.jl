module Lineage
include("missing_tree.jl")
end
module Extinct
include("check.jl")
end
module Zero
include("edge.jl")
end
append!(ARGS, ["raycon/annulus_heating", "raycon/raycon"])
include(joinpath(pwd(), "test", "runtests.jl"))
