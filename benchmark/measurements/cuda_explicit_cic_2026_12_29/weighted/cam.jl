using Test
import MPI
@assert !MPI.Initialized()
@testset "CAM-CL prime lines and rounded intervals" begin
    include("camreview.jl")
end
@assert !MPI.Initialized()
@show Sys.maxrss()
