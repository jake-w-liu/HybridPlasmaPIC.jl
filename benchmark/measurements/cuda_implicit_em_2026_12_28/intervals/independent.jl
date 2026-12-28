using HybridPlasmaPIC, Test, Serialization, LinearAlgebra
import CUDA
@assert VERSION >= v"1.13.0" && Threads.nthreads() == BLAS.get_num_threads() == 1
@assert CUDA.functional() && CUDA.cuFFT.functional()
@assert !only(m for (k, m) in Base.loaded_modules if k.name == "MPI").Initialized()
@assert realpath(pkgdir(HybridPlasmaPIC)) == realpath(pwd())
CUDA.allowscalar(false)
const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
println((;
    VERSION,
    cuda = pkgversion(CUDA),
    device = CUDA.name(CUDA.device()),
    threads = Threads.nthreads(),
    project = Base.active_project(),
    package = pathof(HybridPlasmaPIC),
))
dev(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
dev(p::ParticleSet{D,T}) where {D,T} =
    ParticleSet{D,T}(map(dev, p.x), map(dev, p.v), dev(p.weight), dev(p.id), dev(p.tag), p.q, p.m)
snapshot(st) = cuda_implicit_em_host_snapshot(st)

include("dense.jl")
GC.gc(true)
CUDA.synchronize()
include("extras.jl")
