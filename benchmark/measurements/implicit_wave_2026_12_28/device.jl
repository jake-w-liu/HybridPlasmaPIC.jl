using HybridPlasmaPIC, Test, LinearAlgebra
import CUDA
BLAS.set_num_threads(1)
@assert VERSION == v"1.13.5" && Threads.nthreads() == BLAS.get_num_threads() == 1
@assert startswith(realpath(pathof(HybridPlasmaPIC)), realpath(pwd()))
@assert CUDA.functional() && CUDA.cuFFT.functional()
CUDA.allowscalar(false)
println(
    "Julia ",
    VERSION,
    " package ",
    pathof(HybridPlasmaPIC),
    " CUDA.jl ",
    pkgversion(CUDA),
    " device ",
    CUDA.name(CUDA.device()),
)
flush(stdout)
module Wave
include(joinpath(pwd(), "benchmark", "cuda_implicit_wave.jl"))
end
GC.gc()
module Loading
include(joinpath(pwd(), "benchmark", "cuda_implicit_loading.jl"))
end
GC.gc()
module Proper
include(joinpath(pwd(), "benchmark", "cuda_implicit_relativistic.jl"))
end
GC.gc()
module PEC
include(joinpath(pwd(), "benchmark", "cuda_pec_midpoint.jl"))
@testset "PEC capacitor, wave, separate h, dx and loading" refinements()
end
