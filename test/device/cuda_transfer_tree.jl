using HybridPlasmaPIC, Test, Random
import CUDA
CUDA.functional() || error("NVIDIA GPU required")
CUDA.allowscalar(false)
const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
const Record = NTuple{4,Float64}

function serial(values)
    while length(values) > 1
        values = [
            i == length(values) ? values[i] : map(+, values[i], values[i+1]) for
            i = 1:2:length(values)
        ]
    end
    return only(values)
end

@testset "Fixed pair order for CUDA source work and impulse" begin
    st = (status = X._CHStatus(undef, 3), stream = CUDA.stream())
    out = Vector{Record}(undef, 1)
    reduce_on_device(a) = X._ces_bath_sum!(st, X._CESBathBuffer(a), out)
    rng = Xoshiro(913)
    for k in
        (1, 2, 3, 17, 127, 255, 256, 257, 511, 512, 513, 1023, 4097, 65535, 65536, 65537, 131075)
        a = [
            (
                randn(rng),
                ldexp(randn(rng), rand(rng, -900:900)),
                (1.0, 0x1p-55, -1.0, 0x1p-55)[mod1(i, 4)],
                -0.0,
            ) for i = 1:k
        ]
        result = reduce_on_device(a)
        @test isequal(result, serial(a))
        @test signbit(last(result))
    end
    # The overflow occurs either inside a tile or while joining two roots.
    # Both stages report their error and clear the status on the next call.
    z = (0.0, 0.0, 0.0, 0.0)
    for distance in (1, 128, 256, 65536), component = 1:4
        a = fill(z, distance + 1)
        a[1] = a[end] = Base.setindex(z, floatmax(Float64), component)
        @test_throws ArgumentError reduce_on_device(a)
        @test reduce_on_device([z, z, z]) == z
    end
end
