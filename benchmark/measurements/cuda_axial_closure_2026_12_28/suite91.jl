include("helpers91.jl")
include(joinpath(ROOT91, "test", "support", "TestSupport.jl"))
module Serial91
using Test
@testset "serial Ohm" begin
    include(joinpath(Main.ROOT91, "test", "electrons", "ohms_law.jl"))
end
end
flush(stdout)
module D1CUDA91
using Test
@testset "D1 hybrid" begin
    include(joinpath(Main.ROOT91, "test", "device", "cuda_hybrid.jl"))
end
end
flush(stdout)
module D1RK91
using Test
@testset "D1 RK4" begin
    include(joinpath(Main.ROOT91, "test", "device", "cuda_hybrid_rk4.jl"))
end
end
flush(stdout)
include("legacy91.jl")
include("science91.jl")
include("bench91.jl")
include("extra91.jl")
