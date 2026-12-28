using HybridPlasmaPIC, CUDA, Test
@show VERSION Base.pkgversion(CUDA) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC)
CUDA.allowscalar(false)
module Standalone
include(joinpath(pwd(), "test/device/cuda_cartesian_coulomb.jl"))
end
module Combined
include(joinpath(pwd(), "test/device/cuda_cartesian_bath_coulomb.jl"))
end
