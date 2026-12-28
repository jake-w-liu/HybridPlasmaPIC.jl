include("inventory_pre.jl")
include(joinpath(pwd(), "test/support/TestSupport.jl"))
module Exact
using Test
@testset "Exact arithmetic" begin
    include(joinpath(pwd(), "test/utils/exact_arithmetic.jl"))
end
end
module Electrostatic
using Test
@testset "Periodic electrostatic collections" begin
    include(joinpath(pwd(), "test/models/electrostatic.jl"))
end
end
