using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() || error("The RK4 combinations require a physical NVIDIA GPU")
CUDA.allowscalar(false)
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
const H = HybridPlasmaPIC

@testset "An intermediate RK4 cancellation must retain later rates $T" for T in (Float32, Float64)
    status = CUDA.CuArray{Int64,1,CUDA.DeviceMemory}(zeros(Int64, 3))
    arrays(value) = ntuple(_ -> CUDA.CuArray{T,2,CUDA.DeviceMemory}(fill(T(value), 2, 3)), 3)
    op = H._RK4Affine(T(1 / 4), 6)
    for (x, y) in ((1, 1 // 2), (1, -1 // 2), (0, 1 // 2))
        start = arrays(x)
        rates = map(arrays, (1, -1 // 2, 1 // 4, y))
        @test !H._rk4_affine_native(op, T(x), T(1), T(-1 / 2), T(1 / 4), T(y)).resolved
        CUDA.@cuda fastmath = false threads = 256 K._ch_affine!(status, start, start, rates, op, 6)
        @test all(iszero, Array(status))
        expected = T(x + (1 // 2 + y) / 24)
        @test all(a -> all(==(expected), Array(a)), start)
    end
end
