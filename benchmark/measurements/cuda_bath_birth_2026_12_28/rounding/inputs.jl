using HybridPlasmaPIC, Test
import CUDA
include(joinpath(pwd(), "test/support/TestSupport.jl"))
@assert CUDA.functional() && CUDA.cuFFT.functional()
CUDA.allowscalar(false)
@show VERSION Base.pkgversion(CUDA) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC)
const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
@testset "Rounded ratios near a half spacing" begin
    setprecision(256) do
        for T in (Float32, Float64), e in (-52, 0, 37), sign in (-1, 1)
            a = big(1) << (precision(T) + 1)
            for n = -9:9, d = -9:9
                r = sign * ((a + n) // (a + d))
                r *= (big(2)^max(0, e) // big(2)^max(0, -e))
                ref = T(BigFloat(numerator(r)) / BigFloat(denominator(r)))
                @test X._ch_round_input(T, r) === ref
                @test X._ch_round_input(T, Rational{Int128}(r)) === ref
            end
        end
    end
end
module Finite
include(joinpath(pwd(), "test/device/cuda_cartesian_growth.jl"))
end
module Yee
include(joinpath(pwd(), "test/device/cuda_yee_em.jl"))
end
module Hybrid
include(joinpath(pwd(), "test/device/cuda_cartesian.jl"))
end
