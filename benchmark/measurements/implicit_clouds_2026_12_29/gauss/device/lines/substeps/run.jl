include("curl.jl")

module Registered
using HybridPlasmaPIC
const ARGS = ["device/cuda_implicit_em", "device/cuda_spectral_maxwell"]
include(joinpath(pkgdir(HybridPlasmaPIC), "test", "runtests.jl"))
end

module Dense
using HybridPlasmaPIC, Test, Serialization, LinearAlgebra
import CUDA
dev(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
dev(p::ParticleSet{D,T}) where {D,T} =
    ParticleSet{D,T}(map(dev, p.x), map(dev, p.v), dev(p.weight), dev(p.id), dev(p.tag), p.q, p.m)
snapshot(st) = cuda_implicit_em_host_snapshot(st)
include(
    joinpath(
        pkgdir(HybridPlasmaPIC),
        "benchmark",
        "measurements",
        "cuda_implicit_em_2026_12_28",
        "intervals",
        "dense.jl",
    ),
)
@testset "Independent dense solve for the final substep" begin
    for T in (Float64, Float32),
        (order, n) in enumerate(((5,), (5, 3), (5, 3, 3))),
        variable in (false, true)

        @testset "$n $T $variable" begin
            control(n, T, order, variable; n_sub = 3)
        end
    end
end
end

module Waves
using HybridPlasmaPIC
include(joinpath(pkgdir(HybridPlasmaPIC), "benchmark", "cuda_spectral_implicit_wave.jl"))
include("wave.jl")
include("resources.jl")
end
if !isempty(ARGS)
    include("cross.jl")
end
