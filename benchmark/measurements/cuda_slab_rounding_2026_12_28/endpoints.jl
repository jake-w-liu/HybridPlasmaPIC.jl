using HybridPlasmaPIC, Test, Random
import CUDA
const H = HybridPlasmaPIC
const K = Base.get_extension(H, :HybridPlasmaPICCUDAExt)
@assert VERSION >= v"1.13"
@assert CUDA.functional()
CUDA.allowscalar(false)
println(
    "Julia ",
    VERSION,
    ", CUDA ",
    pkgversion(CUDA),
    ", GPU ",
    CUDA.name(CUDA.device()),
    ", scalar indexing disabled",
)
dev(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
function wrap_kernel!(results, cases)
    i = K._ch_index()
    if i <= length(cases)
        @inbounds results[i] = K._dcp_general_wrap(cases[i]...)
    end
    return nothing
end
function audit()
    cases = [
        (3 * 0x1.0p-108, 1.0, -nextfloat(0x1.0p-54), 1.0),
        (prevfloat(0.25), 1.0, 0.875, 1.0),
        (0x1.0p-54, 1.0, -prevfloat(1.0), 1.0),
    ]
    rng = MersenneTwister(873401)
    for j = 1:15000
        L = ldexp(0.5 + rand(rng), rand(rng, -600:600))
        x = ldexp(rand(rng) * L, -rand(rng, 0:100))
        v = rand(rng, (-1, 1)) * L * rand(rng)
        push!(cases, (x, 1.0, v, L))
    end
    for m = 1:399
        x = ldexp(Float64(m), -115)
        for offset = -1:3
            push!(cases, (x, 1.0, -nextfloat(0x1p-54, offset), 1.0))
        end
    end
    result = dev(fill((0.0, Int64(0), false), length(cases)))
    CUDA.@cuda fastmath = false threads = 64 blocks = cld(length(cases), 64) wrap_kernel!(
        result,
        dev(cases),
    )
    Q = Rational{BigInt}
    wrong, badwinds = 0, 0
    for ((x, h, v, L), seen) in zip(cases, Array(result))
        m, r = fldmod(Q(x) + Q(h) * Q(v), Q(L))
        expected = Float64(r) == L ? (0.0, m + 1, true) : (Float64(r), m, true)
        if seen != expected
            wrong += 1
            badwinds += seen[2] != expected[2]
            wrong <= 5 && println(
                "x,h,v,L=",
                (x, h, v, L),
                " got ",
                seen,
                " exact wrapped ",
                expected,
                " cell16=",
                floor(Int, 16 * seen[1] / L) + 1,
                " vs ",
                floor(Int, 16 * expected[1] / L) + 1,
            )
        end
    end
    println("Mismatches ", wrong, " / ", length(cases), " winding errors ", badwinds)
    flush(stdout)
    @test iszero(wrong) && iszero(badwinds)
end
audit()

# The direct router rounds the displacement remainder once before
# combining it with x. Include overflowing products with modest winding.
function long_products()
    rng = MersenneTwister(984107)
    cases = NTuple{4,Float64}[]
    for k = 1:8192
        power = isodd(k) ? 1000 : rand(rng, -600:600)
        L = ldexp(0.5 + rand(rng), power)
        x = ldexp(rand(rng) * L, -rand(rng, 0:100))
        turns = rand(rng, 0:49)
        a = (power + turns) ÷ 2
        h = ldexp(0.5 + rand(rng), a)
        v = rand(rng, (-1, 1)) * ldexp(0.5 + rand(rng), power + turns - a)
        push!(cases, (x, h, v, L))
    end
    output = dev(fill((0.0, Int64(0), false), length(cases)))
    CUDA.@cuda fastmath = false threads = 128 blocks = cld(length(cases), 128) wrap_kernel!(
        output,
        dev(cases),
    )
    Q = Rational{BigInt}
    rounded(r) = Float64(BigFloat(r; precision = 512))
    overflowed = 0
    @testset "One rounded full-product remainder before wrapping" begin
        for ((x, h, v, L), seen) in zip(cases, Array(output))
            overflowed += !isfinite(h * v)
            turns, part = fldmod(Q(h) * abs(Q(v)), Q(L))
            s = signbit(v) ? -1 : 1
            extra, reduced = fldmod(Q(x) + s * Q(rounded(part)), Q(L))
            goal = rounded(reduced)
            wind = s * turns + extra + (goal == L)
            @test seen == (goal == L ? 0.0 : goal, Int64(wind), true)
        end
        @test overflowed > 0
    end
    println((; cases = length(cases), overflowed))
end
long_products()
