# Test the device accumulator independently of the stencil and FFT.
using HybridPlasmaPIC, Test, Random, Statistics
import CUDA
CUDA.functional() || error("Physical CUDA device required")
CUDA.allowscalar(false)
const E = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
println((; julia = VERSION, cuda = pkgversion(CUDA), device = CUDA.name(CUDA.device())))

function collect_terms!(bin, x, T)
    i = Int(CUDA.threadIdx().x) + (Int(CUDA.blockIdx().x) - 1) * Int(CUDA.blockDim().x)
    n = size(x, 1)
    if i <= length(x)
        @inbounds a = x[i]
        E._cex_bin_atom!(bin, n, mod1(i, n), a, T)
    end
    return nothing
end
function finish!(out, bin)
    i = Int(CUDA.threadIdx().x) + (Int(CUDA.blockIdx().x) - 1) * Int(CUDA.blockDim().x)
    if i <= length(out)
        @inbounds out[i] = E._cex_bin_round(bin, length(out), i, eltype(out))
    end
    return nothing
end
function matrix(T, n, rng)
    low, high = T === Float32 ? (-827, 386) : (-1022, 1023)
    m = zeros(Float64, n, 12)
    for i = 1:n
        # Carry large cancelling terms through different accumulation orders.
        for j = 1:4
            a = ldexp(1 + rand(rng), rand(rng, low:high))
            m[i, j], m[i, 4+j] = a, -a
        end
        e = rand(rng, exponent(floatmin(T)):exponent(floatmax(T)))
        p = precision(T)
        if isodd(i)
            base = T(ldexp(1 + rand(rng), e))
            isfinite(base) || (base = floatmax(T))
            m[i, 9] = Float64(base)
            e - p >= low && (m[i, 10] = ldexp(1.0, e - p))
            e - p - 72 >= low && (m[i, 11] = rand(rng, (-1, 0, 1)) * ldexp(1.0, e - p - 72))
        else
            for j = 9:12
                m[i, j] = ldexp(rand(rng, (-1, 1)) * (1 + rand(rng)), rand(rng, low:high))
            end
        end
        i % 3 == 0 && (m[i, :] .*= -1)
        shuffle!(rng, view(m, i, :))
    end
    for sign in (-1, 1)
        k = sign < 0 ? 0 : 5
        a = Float64(floatmin(T))
        b = Float64(floatmax(T))
        m[k+1:k+5, :] .= 0
        m[k+1, 1:2] .= (sign * a, -sign * a)
        m[k+2, 1:2] .= (sign * b, sign * b)
        m[k+3, 1:2] .= (sign * nextfloat(a), -sign * a)
        m[k+4, 1:2] .= (sign * b, -sign * prevfloat(b))
        m[k+5, 1:2] .= (sign * a, sign * a)
        if T === Float32
            m[k+3, 1:2] .= (sign * a, -sign * ldexp(1.0, -150))
            m[k+4, 1:2] .= (sign * a, -sign * nextfloat(ldexp(1.0, -150)))
        end
    end
    return m
end

function stress(T)
    n = 32768
    x = matrix(T, n, Xoshiro(125))
    bins = CUDA.zeros(Int64, n * E._cex_bins(T))
    y = CUDA.zeros(T, n)
    function compute(host)
        data = CUDA.CuArray{Float64,2,CUDA.DeviceMemory}(host)
        fill!(bins, Int64(0))
        CUDA.@cuda threads = 128 blocks = cld(length(x), 128) collect_terms!(bins, data, T)
        CUDA.@cuda threads = 128 blocks = cld(n, 128) finish!(y, bins)
        return Array(y)
    end
    actual = compute(x)
    @test isequal(actual, compute(reverse(x, dims = 2)))
    invalid = ties = errors = converted = 0
    for i in axes(x, 1)
        exact = sum(Rational{BigInt}, view(x, i, :))
        # Twelve Float64 inputs span at most 2102 bits. A conversion
        # through the default BigFloat precision can turn a near tie
        # into an exact midpoint. Require an exact intermediate here.
        wide = BigFloat(exact; precision = 2200)
        setprecision(BigFloat, 2200) do
            @assert Rational{BigInt}(wide) == exact
        end
        ref = T(wide)
        direct = T(exact)
        if direct != ref
            converted += 1
            @assert abs(exact - Rational{BigInt}(ref)) < abs(exact - Rational{BigInt}(direct))
            println((; T, i, ref, direct, device = actual[i]))
        end
        valid = iszero(exact) || isfinite(ref) && abs(ref) >= floatmin(T)
        invalid += !valid
        ties += valid && T(Float64(wide)) != ref
        ok = valid ? isequal(actual[i], ref) : isnan(actual[i])
        errors += !ok
        !ok && errors <= 4 && println((; T, i, ref, actual = actual[i], valid, terms = x[i, :]))
    end
    println((;
        T,
        n,
        invalid,
        different_from_two_roundings = ties,
        different_from_default_conversion = converted,
        errors,
        bin_bytes = sizeof(bins),
    ))
    @test errors == 0
    @test invalid > 0
    T === Float32 && @test ties > 0
end
@testset "Signed digit carry and rounding $T" for T in (Float32, Float64)
    stress(T)
end
