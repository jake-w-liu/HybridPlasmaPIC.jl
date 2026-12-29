include("common.jl")
include(joinpath(pwd(), "test/support/TestSupport.jl"))
module PublicTests
include(joinpath(pwd(), "test/device/cuda_coupling.jl"))
end
module ReplayTests
include(joinpath(pwd(), "test/device/cuda_electrostatic_replay.jl"))
end
module CGLTests
include(joinpath(pwd(), "test/device/cuda_cartesian_cgl.jl"))
end
module ExtentTests
include(joinpath(pwd(), "test/device/cuda_cartesian_extent.jl"))
end
include("controls.jl")
include("discrete.jl")
