include("header.jl")
module IssuerProbe
include("issuer.jl")
end
module SuppliedTests
using HybridPlasmaPIC
include(joinpath(pkgdir(HybridPlasmaPIC), "test/device/cuda_cartesian_growth.jl"))
end
include("independent.jl")
CUDA.synchronize()
