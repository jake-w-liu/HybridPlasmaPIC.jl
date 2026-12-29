using HybridPlasmaPIC, Test
import CUDA
@assert VERSION == v"1.13.5"
@assert startswith(pathof(HybridPlasmaPIC), pwd())
@assert CUDA.functional() && CUDA.cuFFT.functional()
CUDA.allowscalar(false)
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() pkgversion(CUDA) CUDA.device()
const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
dev(x::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(x)
dps(p::ParticleSet{D,T}) where {D,T} =
    ParticleSet{D,T}(map(dev, p.x), map(dev, p.v), dev(p.weight), dev(p.id), dev(p.tag), p.q, p.m)
function cert(s, h)
    X._ces_scope(s) do
        fill!(s.status, 0)
        X._cpem_certificate!(s, s.fields, s.fields, h, 1.0)
    end
end

println(CUDA.name(CUDA.device()))
