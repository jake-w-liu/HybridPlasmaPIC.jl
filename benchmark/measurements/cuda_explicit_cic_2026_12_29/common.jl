using LinearAlgebra
LinearAlgebra.BLAS.set_num_threads(1)
using HybridPlasmaPIC, Test
import CUDA
@assert VERSION == v"1.13.5"
@assert realpath(pathof(HybridPlasmaPIC)) == realpath(joinpath(pwd(), "src", "HybridPlasmaPIC.jl"))
@assert CUDA.functional() && CUDA.cuFFT.functional()
CUDA.allowscalar(false)
println(
    "julia=",
    VERSION,
    " cuda=",
    pkgversion(CUDA),
    " gpu=",
    CUDA.name(CUDA.device()),
    " BLAS=",
    BLAS.get_num_threads(),
    " path=",
    pathof(HybridPlasmaPIC),
)
const H = HybridPlasmaPIC
const CX = Base.get_extension(H, :HybridPlasmaPICCUDAExt)
gpu(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
to_device(p::ParticleSet{D,T}) where {D,T} =
    ParticleSet{D,T}(map(gpu, p.x), map(gpu, p.v), gpu(p.weight), gpu(p.id), gpu(p.tag), p.q, p.m)
