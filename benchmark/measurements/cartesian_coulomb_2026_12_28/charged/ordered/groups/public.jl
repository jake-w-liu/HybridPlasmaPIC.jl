module Combined
include(joinpath(pwd(), "test/device/cuda_cartesian_bath_coulomb.jl"))
end
module Standalone
include(joinpath(pwd(), "test/device/cuda_cartesian_coulomb.jl"))
end
