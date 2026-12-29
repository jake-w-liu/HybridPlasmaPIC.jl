using Test
import MPI
@assert !MPI.Initialized()
@testset "CUDA coupling, invariants and launch costs" begin
    include("range.jl")
    include("paired.jl")
end
module HybridPhysics
include("physics.jl")
end
@assert !MPI.Initialized()
@show Sys.maxrss()
