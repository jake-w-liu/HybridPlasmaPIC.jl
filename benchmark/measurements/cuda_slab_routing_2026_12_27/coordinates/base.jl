using Test, HybridPlasmaPIC, LinearAlgebra
import CUDA, MPI
BLAS.set_num_threads(1)
@assert VERSION == v"1.13.5"
@assert Threads.nthreads() == 1
@assert realpath(pkgdir(HybridPlasmaPIC)) == realpath(pwd())
@assert !MPI.Initialized()
@assert CUDA.functional()
@assert length(collect(CUDA.devices())) == 1
CUDA.allowscalar(false)
println((;
    VERSION,
    package = pkgdir(HybridPlasmaPIC),
    cuda = pkgversion(CUDA),
    gpu = CUDA.name(CUDA.device()),
    mpi = MPI.Initialized(),
    blas = BLAS.get_num_threads(),
))
flush(stdout)
function finish()
    CUDA.synchronize()
    @assert !MPI.Initialized()
    println((; mpi = MPI.Initialized(), rss = Sys.maxrss()))
end
