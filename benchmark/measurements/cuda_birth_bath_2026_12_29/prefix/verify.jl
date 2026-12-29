ENV["STRICT_TAIL"] = "1"
include("falsifier.jl")
GC.gc()
CUDA.reclaim()
module Combined
using HybridPlasmaPIC
include(joinpath(pkgdir(HybridPlasmaPIC), "test", "device", "cuda_cartesian_bath_growth.jl"))
end
GC.gc()
CUDA.reclaim()
module Profiles
include("../cost.jl")
end
@show Sys.maxrss()
