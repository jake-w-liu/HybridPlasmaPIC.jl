module FocusedA214
using HybridPlasmaPIC, Test
using Serialization: serialize
import CUDA
CUDA.allowscalar(false)
resident(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
resident(p::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(resident, p.x),
    map(resident, p.v),
    resident(p.weight),
    resident(p.id),
    resident(p.tag),
    p.q,
    p.m,
)
snapshot(st) = cuda_implicit_em_host_snapshot(st)
end
