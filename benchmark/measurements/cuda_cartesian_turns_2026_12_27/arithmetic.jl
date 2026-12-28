# Compare represented device trajectories with exact dyadic translations.
# No host arithmetic contributes to the GPU output.
using HybridPlasmaPIC, Test, Random
import CUDA
CUDA.functional() || error("A physical NVIDIA GPU is required")
CUDA.allowscalar(false)
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
const Q = Rational{BigInt}

function flights!(out, x, v, h, widths, tails, n)
    i = K._ch_index()
    if i <= n
        @inbounds begin
            L = widths[i]
            p = K._ch_drift_position(x[i], v[i], h[i], L)
            y = HybridPlasmaPIC._periodic_coordinate(p, zero(L), L, L)
            if eltype(x) === Float32
                z, tail = K._cx_compensated_drift(x[i], tails[i], v[i], h[i], L)
                out[i] = (p, y, z, tail)
            else
                out[i] = (p, y, 0.0, 0.0)
            end
        end
    end
    return nothing
end

function check_drift(T)
    rng = Xoshiro(170)
    tested, unchanged, mismatch = 0, 0, 0
    maxulp, maxlow = 0.0, 0.0
    large, fractional = 0, 0
    maxpower = T === Float32 ? 120 : 1000
    n = 12000
    rows = map(1:n) do i
        L = T(0.5 + rand(rng))
        x = min(rand(rng, T) * L, prevfloat(L))
        v = rand(rng, (-1, 1)) * T(0.5 + rand(rng))
        h = ldexp(T(0.5 + rand(rng)), rand(rng, -10:maxpower))
        tail = T === Float32 ? (isodd(i) ? -1.0 : 1.0) * Float64(eps(x)) / 8 : 0.0
        (x, v, h, L, tail)
    end
    x, v, h, L, low = ntuple(i -> CUDA.CuArray(getindex.(rows, i)), 5)
    out = CUDA.CuArray{Tuple{T,T,T,Float64}}(undef, n)
    CUDA.@cuda fastmath = false threads = 128 blocks = cld(n, 128) flights!(out, x, v, h, L, low, n)
    for (row, r) in zip(rows, Array(out))
        a, b, c, width, tail = row
        p, y, z, error = r
        if abs(b * c) < width
            isequal(p, a + b * c) || throw(ArgumentError("short flight changed"))
            unchanged += 1
            continue
        end
        abs(b * c) > maxintfloat(T) * width && (large += 1)
        iszero(fma(b, c, -(b * c))) || (fractional += 1)
        exact = mod(Q(a) + Q(b) * Q(c), Q(width))
        distance = abs(Q(y) - exact)
        periodic = min(distance, Q(width) - distance)
        ulp = Float64(periodic / Q(eps(width)))
        maxulp = max(maxulp, ulp)
        if T === Float32
            d = abs(Q(z) + Q(error) - exact - Q(tail))
            err = min(d, abs(Q(width) - d))
            maxlow = max(maxlow, Float64(err / Q(eps(Float64(width)))))
        end
        tested += 1
        ulp > 1 && (mismatch += 1)
    end
    println((; T, tested, unchanged, large, fractional, mismatch, maxulp, maxlow))
    @test tested > 10000 && unchanged > 0 && large > 5000 && fractional > 5000
    @test iszero(mismatch)
    @test maxlow <= 1
end

println((; julia = VERSION, cuda = pkgversion(CUDA), device = CUDA.name(CUDA.device())))
@testset "Long flight against exact represented factors" begin
    check_drift(Float32)
    check_drift(Float64)
end
