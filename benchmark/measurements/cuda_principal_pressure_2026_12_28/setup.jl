using HybridPlasmaPIC, Test, Serialization, LinearAlgebra
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("Need device")
CUDA.allowscalar(false)
const cu = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
@show VERSION pkgversion(CUDA) CUDA.device() CUDA.name(CUDA.device()) Threads.nthreads() BLAS.get_num_threads()
flush(stdout)
resident(a::Array{T,D}) where {D,T} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
resident(ps::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(resident, ps.x),
    map(resident, ps.v),
    resident(ps.weight),
    resident(ps.id),
    resident(ps.tag),
    ps.q,
    ps.m,
)
function ions(T, n, dx, mass = T(1024))
    D = length(n)
    ps = ParticleSet{D,T}(prod(n); m = mass)
    for (i, I) in enumerate(CartesianIndices(n))
        for d = 1:D
            ps.x[d][i] = (I[d] - 1) * dx[d]
        end
        ps.weight[i] = prod(dx)
    end
    resident(ps)
end
