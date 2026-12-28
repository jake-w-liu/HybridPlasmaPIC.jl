using HybridPlasmaPIC, Test
import CUDA
const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
@assert startswith(pathof(X), pwd())
@assert CUDA.functional()
CUDA.allowscalar(false)
native(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
function probe(T, a, b)
    n = (2, 2)
    vec(x) = ntuple(_ -> native(fill(x, n)), 3)
    lead, lag, out = vec(a), vec(b), vec(zero(T))
    drift, amplitude = native(zeros(T, n)), native(zeros(T, n))
    st = (status = native(zeros(Int64, 3)), stream = CUDA.stream())
    try
        X._ch_launch!(st, "test output", X._cc_output!, prod(n), out, drift, amplitude, lead, lag)
        return (; valid = true, output = first(Array(out[1])), drift = maximum(drift))
    catch e
        e isa ArgumentError || rethrow()
        occursin("category 12", e.msg) || rethrow()
        return (; valid = false, output = first(Array(out[1])), drift = maximum(drift))
    end
end
@testset "CAM-CL magnetic mean correctly rejects lost nonzero values" for T in (Float32, Float64)
    lo, hi = floatmin(T), floatmax(T)
    for (a, b, valid) in (
        (nextfloat(lo), -lo, false),
        (-nextfloat(lo), lo, false),
        (nextfloat(lo, 2), -lo, false),
        (lo, -lo, true),
        (hi, hi, true),
        (lo, lo, true),
        (zero(T), -zero(T), true),
        (lo, nextfloat(lo), false),
    )
        r = probe(T, a, b)
        println((; T, a, b, valid, r))
        @test r.valid == valid
        valid && @test r.output == T((Rational{BigInt}(a) + Rational{BigInt}(b)) / 2)
    end
end
