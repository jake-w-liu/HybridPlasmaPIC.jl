using HybridPlasmaPIC, Test
import CUDA
@show VERSION Base.pkgversion(CUDA) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC)
module Tests
include(joinpath(pwd(), "test/device/cuda_cartesian_bath_growth.jl"))
end
module Exposure
include(joinpath(pwd(), "benchmark/measurements/cuda_bath_birth_2026_12_28/exposure.jl"))
end
module Cost
include(joinpath(pwd(), "benchmark/measurements/cuda_bath_birth_2026_12_28/cost.jl"))
end
@show Sys.maxrss()

module Other
include(joinpath(pwd(), "test/device/cuda_cartesian_growth.jl"))
end

module Bath
include(joinpath(pwd(), "test/device/cuda_electrostatic_cartesian_bath.jl"))
end
module OtherD1
include(joinpath(pwd(), "test/device/cuda_electrostatic.jl"))
end
module Combinations
include(joinpath(pwd(), "test/device/cuda_cartesian_bath_coulomb.jl"))
end
