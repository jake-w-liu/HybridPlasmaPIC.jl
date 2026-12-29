import MPI
@assert !MPI.Initialized()
using LinearAlgebra, Test, Serialization
BLAS.set_num_threads(1)
using HybridPlasmaPIC
import CUDA
@assert VERSION == v"1.13.5"
@assert Threads.nthreads() == BLAS.get_num_threads() == 1
@assert CUDA.functional() && CUDA.cuFFT.functional()
@assert realpath(pathof(HybridPlasmaPIC)) == realpath(joinpath(pwd(), "src", "HybridPlasmaPIC.jl"))
CUDA.allowscalar(false)
println((;
    VERSION,
    cuda = pkgversion(CUDA),
    gpu = CUDA.name(CUDA.device()),
    path = pathof(HybridPlasmaPIC),
    project = Base.active_project(),
    threads = Threads.nthreads(),
    blas = BLAS.get_num_threads(),
))
flush(stdout)
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
gpu(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
to_gpu(p::ParticleSet{D,T}) where {D,T} =
    ParticleSet{D,T}(map(gpu, p.x), map(gpu, p.v), gpu(p.weight), gpu(p.id), gpu(p.tag), p.q, p.m)
