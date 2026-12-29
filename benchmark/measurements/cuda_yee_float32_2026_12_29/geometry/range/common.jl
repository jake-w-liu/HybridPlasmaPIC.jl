using HybridPlasmaPIC, Test, LinearAlgebra
import CUDA
BLAS.set_num_threads(1)
CUDA.allowscalar(false)
println((
    VERSION,
    pkgversion(CUDA),
    CUDA.name(CUDA.device()),
    CUDA.functional(),
    CUDA.cuFFT.functional(),
))
@assert CUDA.functional() && CUDA.cuFFT.functional()
dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
function pop(
    T;
    q = 0,
    m = 1,
    n = 0,
    x = zeros(T, n),
    vx = zero(T),
    vy = zero(T),
    vz = zero(T),
    weight = one(T),
)
    p = ParticleSet{1,T}(n; q, m)
    only(p.x) .= x
    p.v[1] .= vx
    p.v[2] .= vy
    p.v[3] .= vz
    p.weight .= weight
    ParticleSet{1,T}(map(dev, p.x), map(dev, p.v), dev(p.weight), dev(p.id), dev(p.tag), p.q, p.m)
end
