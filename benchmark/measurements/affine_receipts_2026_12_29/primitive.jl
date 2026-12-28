using HybridPlasmaPIC, LinearAlgebra, Test, Random
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
@show VERSION Threads.nthreads() BLAS.get_num_threads() pathof(H)
pow2(e) = Q(2)^e
sgn(x) = x > 0 ? 1 : x < 0 ? -1 : 0
# Determine the sign of a + b/sqrt(c) relative to an exact point x
# from the order and squared distances to a. No integer-root or rounded estimates.
function relation(a, b, c, x)
    d = x - a
    u, v = sgn(b), sgn(d)
    u == v || return sgn(u - v)
    return u * sgn(b * b - c * d * d)
end
word(T) = T === Float16 ? UInt16 : T === Float32 ? UInt32 : UInt64
function check_point(::Type{T}, a, b, c, output) where {T}
    at_zero = relation(a, b, c, Q(0))
    edge = (Q(floatmax(T)) + pow2(exponent(floatmax(T)) + 1)) / 2
    if output === nothing
        return relation(a, b, c, edge) >= 0 || relation(a, b, c, -edge) <= 0
    end
    isfinite(output) || return false
    if iszero(output)
        return signbit(output) == (at_zero < 0) &&
               relation(a, b, c, Q(nextfloat(zero(T))) / 2) <= 0 &&
               relation(a, b, c, -Q(nextfloat(zero(T))) / 2) >= 0
    end
    signbit(output) == (at_zero < 0) || return false
    even = iseven(reinterpret(word(T), output))
    prev = prevfloat(output)
    succ = nextfloat(output)
    lo = isfinite(prev) ? (Q(prev) + Q(output)) / 2 : -edge
    hi = isfinite(succ) ? (Q(succ) + Q(output)) / 2 : edge
    y, z = relation(a, b, c, lo), relation(a, b, c, hi)
    return (y > 0 || (y == 0 && even)) && (z < 0 || (z == 0 && even))
end
function trial(T, a, b, c)
    out = try
        H._round_inverse_root_sum(T, a, b, c, "A186")
    catch e
        e isa ArgumentError && occursin("outside its materialized range", e.msg) || rethrow()
        nothing
    end
    check_point(T, a, b, c, out) || error((T, a, b, c, out))
    nothing
end
function traverse(T)
    rng = Xoshiro(186)
    half = T === Float16
    U = word(T)
    top = reinterpret(U, floatmax(T))
    # Sample every adjacent non-negative IEEE half pair, including the last carry.
    # For the wider formats combine stratified random words and every binade boundary.
    entries = if half
        collect(zero(U):top)
    else
        vcat(
            [rand(rng, zero(U):top) for _ = 1:800],
            [
                reinterpret(U, ldexp(one(T), e)) for
                e = exponent(nextfloat(zero(T))):exponent(floatmax(T))
            ],
            U[0, 1, 2, 3, top-1, top],
        )
    end
    count = 0
    for (i, w) in enumerate(entries)
        m = reinterpret(T, w)
        y = (Q(m) + (w == top ? pow2(exponent(m) + 1) : Q(nextfloat(m)))) / 2
        for side in (-1, 1)
            a =
                (iseven(i) ? 1 : -1) *
                (half ? Q(7, 11) : Q(7, 11) * pow2(rand(rng, (-1100, -300, -30, 0, 700, 1250))))
            b = (side * y - a) * Q(13, 17)
            base = Q(169, 289)
            trial(T, a, b, base)
            count += 1
            # Perturb the *squared* denominator so the sign of an irrational near a tie matters.
            adjustment = pow2(-(half ? 130 : 2500))
            for dir in (half ? (isodd(i) ? 1 : -1,) : (-1, 1))
                trial(T, a, b, base * (1 + dir * adjustment))
                count += 1
            end
        end
    end
    for _ = 1:1400
        randq() = Q(rand(rng, -100000:100000), rand(rng, 1:2000)) * pow2(rand(rng, -1800:1800))
        a, b, c = randq(), randq(), abs(randq())
        iszero(c) && continue
        trial(T, a, b, c)
        count += 1
    end
    for m in (Q(0), Q(1), -Q(2), pow2(1250), -pow2(-1200)),
        n in (Q(0), -Q(1), Q(1), -m),
        c in (Q(1), Q(3))

        trial(T, m, n, c)
        count += 1
    end
    println("Independent IEEE checks for ", T, " = ", count)
end
for T in (Float16, Float32, Float64)
    @time traverse(T)
end
# No Julia's random Float64 draw is assumed. These are representable azimuths
# supplied by a valid user RNG and cosine zero, large longitudinal cancellation.
module ScatterProbe
using HybridPlasmaPIC, Test
include(joinpath(pwd(), "test/particles/support/collisions.jl"))
@testset "Independent equal-mass scattering" begin
    for T in (Float32, Float64),
        (k, h) in (
            T == Float32 ? ((60, 10), (85, 80), (100, 100), (120, 119)) :
            ((40, 0), (72, 0), (100, 0), (140, 128), (400, 600), (600, 800), (900, 1000))
        )

        turn = ldexp(one(T), -k)
        speed = ldexp(one(T), h)
        ps = particles(T, [-speed, zero(T), zero(T)])
        rng = Draws(fill(:normal => 0, 3)..., :uniform => 0, :uniform => 0.5, :uniform => turn)
        collide_neutral_mcc!(ps, 1; nσ = 1, T_n = 0, m_n = 1, rng)
        got = map(only, ps.v)
        # Relative speed is speed. v_out = speed*(cos(2πt)-1, sin(2πt),0)/2.
        # The half-angle formula avoids the cancellation at cos(2πt) ≈ 1.
        target = setprecision(BigFloat, 620) do
            angle = big(pi) * BigFloat(turn)
            (T(-BigFloat(speed) * sin(angle)^2), T(BigFloat(speed) * sin(2angle) / 2), zero(T))
        end
        println("T=", T, " k=", k, " h=", h, " received=", got, " expected=", target)
        @test got === target
        @test length(rng.record) == 6
    end
end
end
