using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() || error("Physical CUDA required")
CUDA.allowscalar(false)
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
const S = HybridPlasmaPIC.SpectralOperators
device(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)

# The nullspace consists of the independent DC and Nyquist choices.
# Form each parity class from its first host element.
function reference(a, gain)
    T = eltype(a)
    indices = CartesianIndices(a)
    coordinate(j, d) = iseven(size(a, d)) ? 1 + mod(j - 1, 2) : 1
    ref = map(I -> a[ntuple(d -> coordinate(I[d], d), ndims(a))...], indices)
    m = maximum(abs, a)
    delta = maximum(abs, a .- ref)
    center = m != 0 && delta <= sqrt(eps(T)) * m
    threshold = center ? 2delta : -one(T)
    values = center ? ifelse.(abs.(ref) .> threshold, a .- ref, a) : a
    safe = S._fft_safe_magnitude(T, length(a), gain)
    scale = S._fft_input_scale(center ? 4delta : m, safe)
    return T[scale, threshold], values ./ scale
end

function compare(n, T)
    # Force even a normal minimum to round to zero beside a maximum,
    # in both precisions, when the unscaled data span the full range.
    gain = T(2)^68
    fourier = (;
        input = device(zeros(Complex{T}, n)),
        accumulator = device(zeros(Complex{T}, n)),
        decision = device(zeros(T, 2)),
    )
    st = (; g = (; gain), fourier, status = device(zeros(Int64, 3)))
    charge = device(zeros(T, n))
    function check(a; reject = false)
        copyto!(charge, a)
        fill!(st.status, 0)
        K._cex_fft_input!(st, charge)
        codes = Array(st.status)
        @test isequal(Array(charge), a)
        if reject
            @test codes[1] == 8
        else
            @test codes == zeros(Int64, 3)
            decision, expected = reference(a, gain)
            @test isequal(Array(fourier.decision), decision)
            @test isequal(Array(fourier.input), complex.(expected))
        end
    end
    check(zeros(T, n))
    # Each nonconstant case has a witness in the last block.
    parity = map(CartesianIndices(n)) do I
        x = sum(d -> iseven(n[d]) && iseven(I[d]) ? 1 << d : 0, eachindex(n))
        iszero(x) ? T(1) : -T(x)
    end
    check(parity)
    near = copy(parity)
    near[end] = nextfloat(near[end])
    check(near)
    values = fill(T(-1), n)
    values[end] = floatmax(T)
    check(values)
    values[end] = T(NaN)
    check(values; reject = true)
    if length(values) > 2
        values[1] = floatmin(T)
        values[end] = floatmax(T)
        check(values; reject = true)
        values[1] = -floatmax(T)
        check(values)
        fill!(values, one(T))
        values[end] = one(T) + sqrt(eps(T))
        check(values)
        values[end] = nextfloat(values[end])
        check(values)
    end
    check(near)
end
@testset "Device selection of parity projection and FFT scale" begin
    for T in (Float32, Float64),
        n in ((1,), (2,), (255,), (256,), (257,), (16, 16), (17, 16, 3), (257, 256))

        @testset "$T $n" begin
            compare(n, T)
        end
    end
end
