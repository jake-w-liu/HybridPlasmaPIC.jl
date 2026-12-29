using HybridPlasmaPIC, Test, LinearAlgebra
import CUDA
const HP = HybridPlasmaPIC
const EXT = Base.get_extension(HP, :HybridPlasmaPICCUDAExt)
@assert realpath(pathof(HP)) == realpath(joinpath(pwd(), "src", "HybridPlasmaPIC.jl"))
@assert realpath(pathof(EXT)) == realpath(joinpath(pwd(), "ext", "HybridPlasmaPICCUDAExt.jl"))
@assert Threads.nthreads() == 1 && BLAS.get_num_threads() == 1
@assert CUDA.functional() && CUDA.cuFFT.functional()
CUDA.allowscalar(false)
@show VERSION pathof(HP) pathof(EXT) pkgversion(CUDA) CUDA.name(CUDA.device()) Threads.nthreads() BLAS.get_num_threads()
flush(stdout)
