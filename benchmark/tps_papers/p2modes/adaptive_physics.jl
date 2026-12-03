# Staged beside the integrity-checked source copies by load_contour_model.
module AdaptiveContourPhysics
using LinearAlgebra, SHA
include("tps_onset.jl")
include("tps_trapped.jl")
include("tps_open_modes.jl")
include("tps_open_kinetics.jl")
import .TPSOpenModes as M
include("native.jl") # pinned network_input, native_maps and terminate
include("census.jl") # pinned census_evaluator
end
