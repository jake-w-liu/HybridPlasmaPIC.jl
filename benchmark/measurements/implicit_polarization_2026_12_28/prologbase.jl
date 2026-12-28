using HybridPlasmaPIC, Test
import CUDA, MPI
@assert VERSION == v"1.13.5"
@assert realpath(pathof(HybridPlasmaPIC)) ==
        realpath(joinpath(@__DIR__, "baseline", "src", "HybridPlasmaPIC.jl"))
@assert CUDA.functional() && CUDA.cuFFT.functional()
@assert !MPI.Initialized()
CUDA.allowscalar(false)
@show VERSION pathof(HybridPlasmaPIC) pkgversion(CUDA) CUDA.name(CUDA.device()) MPI.Initialized() Threads.nthreads()
flush(stdout)
include(joinpath(@__DIR__, popfirst!(ARGS)))
CUDA.synchronize()
@assert !MPI.Initialized()
