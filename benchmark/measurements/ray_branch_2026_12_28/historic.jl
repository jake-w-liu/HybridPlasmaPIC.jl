# Reproduce the earlier comparison with both historical algorithms.
# The live solver is exercised separately by paired.jl and direction.jl.
import HybridPlasmaPIC
Base.ScopedValues.with(HybridPlasmaPIC.Raycon._legacy_branch_replay => true) do
    include(joinpath(pwd(), "benchmark/measurements/ray_launch_2026_12_28/trajectory.jl"))
end
