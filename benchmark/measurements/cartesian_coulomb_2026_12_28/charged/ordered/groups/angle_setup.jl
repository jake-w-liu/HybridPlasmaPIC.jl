using HybridPlasmaPIC, Serialization, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("GPU/cuFFT absent")
CUDA.allowscalar(false)
@show VERSION Base.pkgversion(CUDA) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC)
const M = 4096
const dt = 1 / 16
dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
gpu(p::ParticleSet{D,T}) where {D,T} =
    ParticleSet{D,T}(map(dev, p.x), map(dev, p.v), dev(p.weight), dev(p.id), dev(p.tag), p.q, p.m)
function model(T, cross; n = M)
    rows = map(1:(cross ? 2 : 1)) do i
        p = ParticleSet{1,T}(cross ? n : 2n; q = cross ? 2i - 3 : 0, m = i)
        p.weight .= 1
        for j in eachindex(p.weight)
            p.id[j] = i * M * 2 + j
            p.x[1][j] = (cross ? j - 1 : div(j - 1, 2)) + 0.25
            p.v[3][j] = cross ? (i == 1 ? 1 : -0.5) : (isodd(j) ? 1 : -1)
        end
        gpu(p)
    end
    shared = (; seed = 73, u_floor = 0.125)
    coulomb =
        cross ?
        (;
            shared...,
            gcoeff = 0,
            cross = (; species = (1, 2), pairing = :matched, gcoeff = 1 / dt),
        ) : (; shared..., gcoeff = 2 / dt)
    velocity_bath = (; seed = 73, temperature = 0, frequency = log(2) / dt)
    cuda_electrostatic_stepper(
        (M,),
        (T(M),),
        rows;
        dt,
        shape = NGP(),
        velocity_bath,
        coulomb,
        source_order = :bath_then_coulomb,
        charge_sum = :signed_bins,
    )
end
paths(T, cross) =
    map(x -> joinpath(@__DIR__, "archive-$(T)-$(cross)-$x"), ("raw", "archive", "before", "after"))
snap = cuda_electrostatic_host_snapshot
