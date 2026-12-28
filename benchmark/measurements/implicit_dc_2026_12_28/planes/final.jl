module PriorWriter
include("hist.jl")
end
module ExactProjection
include("crc.jl")
end
module PureSeeds
include("pure.jl")
end
ENV["HPIC_TEST_PROCESSES"] = "1"
include(joinpath(pwd(), "test/runtests.jl"))
