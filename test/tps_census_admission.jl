module TPSUniformCensusTests
include(joinpath(@__DIR__, "..", "benchmark", "tps_papers", "p2modes", "tps_census_test.jl"))
end

module TPSTriadicExtensionTests
include(
    joinpath(@__DIR__, "..", "benchmark", "tps_papers", "p2modes", "tps_census_extension_test.jl"),
)
end
