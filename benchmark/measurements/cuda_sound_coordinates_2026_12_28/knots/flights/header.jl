using HybridPlasmaPIC, Test, LinearAlgebra, Serialization
import CUDA, MPI
@assert !MPI.Initialized() && !haskey(ENV, "PMI_RANK")
@assert VERSION == v"1.13.5"
@assert CUDA.functional() && CUDA.cuFFT.functional()
CUDA.allowscalar(false)
BLAS.set_num_threads(1)
@assert BLAS.get_num_threads() == 1
const cu = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
@assert startswith(pathof(HybridPlasmaPIC), pwd())
println(
    "Path ",
    pathof(HybridPlasmaPIC),
    " Julia ",
    VERSION,
    " CUDA.jl ",
    Base.pkgversion(CUDA),
    " ",
    CUDA.name(CUDA.device()),
    " scalar off, BLAS ",
    BLAS.get_num_threads(),
)
flush(stdout)
device(x::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(x)
device(p::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(device, p.x),
    map(device, p.v),
    device(p.weight),
    device(p.id),
    device(p.tag),
    p.q,
    p.m,
)
