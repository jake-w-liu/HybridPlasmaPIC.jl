using CUDA, Test, HybridPlasmaPIC, LinearAlgebra
@assert VERSION == v"1.13.5"
@assert Threads.nthreads() == 1 && BLAS.get_num_threads() == 1
@assert CUDA.functional() && CUDA.cuFFT.functional()
CUDA.allowscalar(false)
println("CUDA.jl ", pkgversion(CUDA), " ", CUDA.name(CUDA.device()), " ", pathof(HybridPlasmaPIC))
include("oracle103.jl")
@testset "Independent Cartesian Coulomb endpoint" begin
    @test block103(UInt64(0), 0, 0, 0, 0) == (0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8)
    edge103()
    for (T, D, shape, policy, channel, signed) in (
        (Float32, 1, NGP(), :equal, :self, false),
        (Float64, 1, PCS(), :stochastic, :reuse, true),
        (Float32, 2, CIC(), :stochastic, :physical, true),
        (Float64, 2, TSC(), :equal, :matched, false),
        (Float32, 3, PCS(), :stochastic, :self, true),
        (Float64, 3, NGP(), :equal, :physical, false),
    )
        trial103(T, D, shape, policy, channel; signed, deep = true)
    end
end
