using HybridPlasmaPIC, Test
import CUDA, MPI
@assert VERSION >= v"1.13"
@assert realpath(pkgdir(HybridPlasmaPIC)) == realpath(pwd())
@assert CUDA.functional()
@assert !MPI.Initialized()
CUDA.allowscalar(false)
println((;
    julia = VERSION,
    cuda = pkgversion(CUDA),
    mpi = pkgversion(MPI),
    gpu = CUDA.name(CUDA.device()),
    blas = get(ENV, "OPENBLAS_NUM_THREADS", nothing),
))
flush(stdout)
isempty(ARGS) && append!(ARGS, ["device/cuda_host_slab_precision", "device/cuda_slab"])
include(joinpath(pwd(), "test/runtests.jl"))
module ChargeStudy
include(joinpath(pwd(), "benchmark/measurements/cuda_slab_float32_2026_12_29/profile.jl"))
end
CUDA.synchronize()
println((; mpi_started = MPI.Initialized(), rss = Sys.maxrss()))
flush(stdout)

module HostControls
include(joinpath(pwd(), "benchmark/measurements/cuda_slab_float32_2026_12_29/controls.jl"))
end
@assert !MPI.Initialized()
