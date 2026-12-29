using LinearAlgebra, Random, Test
BLAS.set_num_threads(1)
@assert VERSION >= v"1.13" && Threads.nthreads() == BLAS.get_num_threads() == 1
const Q = Rational{BigInt}

# Primary-box comparison for a grid with at most 2^31 cells.
# The sign of a rounded negative zero still identifies the lower side.
function corrected(x::T, dx::T) where {T}
    s = x / dx
    a = floor(Int, s)
    r = s - T(a)
    if r == T(0.5) || (T === Float32 && s >= T(0x1p23))
        if T === Float32 && s >= T(0x1p23)
            a = floor(Int, Float64(x) / Float64(dx))
        end
        distance = fma(-(Float64(a) + 0.5), Float64(dx), Float64(x))
        return a + Int(!signbit(distance))
    end
    return a + Int(r >= T(0.5))
end
function audit(T, observe = nothing)
    rng = Xoshiro(260)
    old = large = wrong = total = ties = negzero = 0
    ks =
        T === Float32 ? (0, 1, 2, 3, 6, 7, 15, 255, 2^21, 2^23 - 1, 2^23, 2^23 + 1, 2^24 - 2) :
        (0, 1, 2, 3, 6, 7, 15, 255, 2^21, 2^23 - 1, 2^23, 2^23 + 1, 2^24 - 2, 2^30 - 1, 2^31 - 2)
    for k in ks, trial = 1:160
        exponent =
            trial <= 3 ? Base.exponent(floatmin(T)) :
            rand(rng, Base.exponent(floatmin(T)):Base.exponent(floatmax(T))-32)
        w = trial == 1 ? one(T) : trial == 2 ? nextfloat(one(T)) : one(T) + rand(rng, T)
        h = ldexp(w, exponent)
        mid = (Q(k) + 1 // 2) * Q(h)
        m = T(mid)
        for x in (prevfloat(m), m, nextfloat(m))
            x >= floatmin(T) && x <= floatmax(T) || continue
            s = x / h
            s < maxintfloat(T) || continue
            truth = floor(Int, Q(x) / Q(h) + 1 // 2)
            isnothing(observe) || observe(x, h, truth)
            before = floor(Int, s) + Int(s - floor(s) >= T(0.5))
            after = corrected(x, h)
            total += 1
            ties += Q(x) == mid
            old += before != truth
            large += before != truth && s >= T(0x1p23)
            wrong += after != truth
            ngap = fma(-(Float64(k) + 0.5), Float64(h), Float64(x))
            negzero += iszero(ngap) && signbit(ngap)
            if after != truth
                error((; T, x, h, s, after, truth))
            end
        end
    end
    println((; T, total, ties, negzero, old, large, wrong))
    @test wrong == 0 && old > 0 && ties > 0
end
@testset "NGP primary coordinate candidates versus rationals" begin
    @test Meta.parse(read(joinpath(@__DIR__, "device_knot.jl"), String)) isa Expr
    for T in (Float32, Float64)
        audit(T)
    end
end
