using HybridPlasmaPIC, Test
import CUDA
module SmallBias
include("smallbias.jl")
end
mode = popfirst!(ARGS)
tree = mode == "before" ? "baseline" : "src"
push!(ARGS, mode, joinpath(@__DIR__, "paired6"))
cd(joinpath(@__DIR__, tree)) do
    @assert realpath(pathof(HybridPlasmaPIC)) == realpath("src/HybridPlasmaPIC.jl")
    Base.include(Main, abspath("benchmark/measurements/cuda_implicit_current_2026_12_28/cost.jl"))
end
module MemoryProbe
include("monitor.jl")
end
module Quadrature
include("loading.jl")
end
