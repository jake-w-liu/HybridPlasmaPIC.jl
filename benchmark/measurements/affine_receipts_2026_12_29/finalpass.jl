module Ratio
include("compact_pre.jl")
end
module Warm
include("warm.jl")
end
include(joinpath(pwd(), "test/support/TestSupport.jl"))
module Primitives
using Test
@testset "Exact arithmetic after compact exponent guard" begin
    include(joinpath(pwd(), "test/utils/exact_arithmetic.jl"))
end
end
module Physics
include("physics.jl")
end
module RF
using Test
@testset "RF heating and restart" begin
    include(joinpath(pwd(), "test/models/toroidal_annulus_ion_rf.jl"))
end
end
module OpenYee
using Test
@testset "Yee open and terminal/drift capture" begin
    include(joinpath(pwd(), "test/models/yee_electromagnetic_open.jl"))
end
end
