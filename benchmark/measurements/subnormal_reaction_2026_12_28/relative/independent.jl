module Ordinary
include("typical_after.jl")
end
module Cancellation
include("base_after.jl")
end
module Margins
include("stress.jl")
end
module Microscopic
include(joinpath(pwd(), "benchmark/measurements/subnormal_reaction_2026_12_28/midpoint/stress.jl"))
end
