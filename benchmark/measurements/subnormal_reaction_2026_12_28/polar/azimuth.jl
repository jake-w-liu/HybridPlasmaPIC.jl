module Azimuth
include("component.jl")
end
module Poles
include("pole.jl")
end
module Saved
include("history.jl")
end
empty!(ARGS)
append!(
    ARGS,
    ["particles/collisions", "particles/ionization_bounds", "integrators/ionizing_electrostatic"],
)
include("suite.jl")
