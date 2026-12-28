using HybridPlasmaPIC, Test, Serialization
import CUDA
@assert VERSION == v"1.13.5"
@assert Threads.nthreads() == 1
@assert CUDA.functional() && CUDA.cuFFT.functional()
CUDA.allowscalar(false)
println((;
    VERSION,
    cuda = pkgversion(CUDA),
    gpuname = CUDA.name(CUDA.device()),
    dev = CUDA.device(),
    pkgpath = pathof(HybridPlasmaPIC),
))
flush(stdout)
