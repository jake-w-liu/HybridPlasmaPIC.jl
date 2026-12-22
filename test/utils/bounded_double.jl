# Numbers of double-double precision that know a bound on their error.
using HybridPlasmaPIC, Random, Test
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const Q = Rational{BigInt}
exactly(x) = Q(x.value[1]) + Q(x.value[2])
less(a, b) = H._bounded_add(a, H._bounded_neg(b))

@testset "The exact result lies within the bound" begin
    rng = Xoshiro(139)
    operations = ((H._bounded_add, +), (less, -), (H._bounded_mul, *), (H._bounded_div, /))
    certain = Dict(Float32 => 0, Float64 => 0)
    for T in (Float32, Float64), _ = 1:60
        draw(k) = T(k == 4 ? 0 : ldexp(2rand(rng) - 1, rand(rng, -20:20)))
        stack = [(H._bounded(x), Q(x)) for x in map(draw, 1:4)]
        for _ = 1:6
            (a, A), (b, B) = rand(rng, stack), rand(rng, stack)
            operation, exact = rand(rng, operations)
            exact === (/) && iszero(B) && continue
            result, value = operation(a, b), exact(A, B)
            H._bounded_decided(result) && @test abs(exactly(result) - value) <= Q(result.error)
            rounded, sure = H._bounded_round(T, result)
            sure && @test rounded === H._from_exact(T, value)
            certain[T] += sure
            push!(stack, (result, value))
        end
    end
    # Nearly all of the results are certain.
    @test certain[Float32] >= 250
    @test certain[Float64] >= 250
end

@testset "Doubtful results are reported" begin
    third = H._bounded(Q(1, 3))
    @test 0 < abs(exactly(third) - 1 // 3) <= Q(third.error) < 1 // big(2)^106
    @test H._bounded_round(Float64, third) == (1 / 3, true)
    # Only an exact zero is a certain zero.
    half, doubt = H._bounded(1 // big(2)), less(third, third)
    @test H._bounded_round(Float64, less(half, half)) == (0.0, true)
    @test H._bounded_round(Float64, doubt) == (0.0, false)
    # The sum lies too close to the middle of two numbers.
    @test !last(H._bounded_round(Float64, H._bounded_add(H._bounded(1.0), H._bounded(2.0^-53))))
    # Numbers beyond 2^±900 and quotients by a doubtful zero are left to other arithmetic.
    big_one = H._bounded(2.0^500)
    for x in (
        H._bounded(2.0^901),
        H._bounded(2.0^-901),
        H._bounded(NaN),
        H._bounded(big(2) // 1 * big(2)^1000),
        H._bounded_mul(big_one, big_one),
        H._bounded_mul(H._bounded(0.0), H._bounded(Inf)),
        H._bounded_div(big_one, H._bounded(2.0^-500)),
        H._bounded_div(third, doubt),
    )
        @test !H._bounded_decided(x)
        @test !last(H._bounded_round(Float64, x))
    end
    @test H._bounded_div(less(half, half), third) === H._bounded(0.0)
end
