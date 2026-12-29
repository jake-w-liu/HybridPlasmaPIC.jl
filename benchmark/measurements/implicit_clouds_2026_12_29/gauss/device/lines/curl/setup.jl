using HybridPlasmaPIC, LinearAlgebra, Test
import CUDA, MPI

@assert realpath(pwd()) == realpath(pkgdir(HybridPlasmaPIC))
@assert realpath(pathof(HybridPlasmaPIC)) == realpath(joinpath("src", "HybridPlasmaPIC.jl"))
@assert CUDA.functional() && CUDA.cuFFT.functional() && !MPI.Initialized()
@assert Threads.nthreads() == BLAS.get_num_threads() == 1
CUDA.allowscalar(false)
println((;
    VERSION,
    cuda = pkgversion(CUDA),
    cufft = pkgversion(CUDA.cuFFT),
    device = CUDA.name(CUDA.device()),
    package = relpath(pathof(HybridPlasmaPIC)),
    threads = Threads.nthreads(),
    blas = BLAS.get_num_threads(),
    mpi = MPI.Initialized(),
))
flush(stdout)
