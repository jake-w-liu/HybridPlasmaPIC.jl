using Test, HybridPlasmaPIC
import CUDA
@show VERSION Base.pkgversion(CUDA) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC)
module Maxwell
include(joinpath(pwd(), "test/device/cuda_spectral_maxwell.jl"))
end
module Coupled
include(joinpath(pwd(), "test/device/cuda_implicit_em.jl"))
end
module Science
include(joinpath(pwd(), "benchmark/cuda_spectral_implicit_wave.jl"))
@testset "Circular wave dispersion" begin
    for T in (Float32, Float64), n in ((9,), (9, 9), (9, 9, 9))
        results = map(h -> runwave(n, T, h), (1 / 2, 1 / 4, 1 / 8))
        for (j, component) in enumerate((:electric, :magnetic, :velocity))
            e = map(x -> x[j], results)
            orders = log2.((e[1] / e[2], e[2] / e[3]))
            println((; n, T, component, orders))
            @test all(x -> 1.8 < x < 2.2, orders)
            @test e[end] < 0.01
        end
    end
end
end
module Cost
include(joinpath(pwd(), "benchmark/measurements/cuda_implicit_em_2026_12_28/cost.jl"))
end
