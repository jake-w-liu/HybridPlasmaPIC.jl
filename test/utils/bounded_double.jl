# Numbers of double-double precision that know a bound on their error.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const Q = Rational{BigInt}
exactly(x) = Q(x.value[1]) + Q(x.value[2])

@testset "The exact result lies within the bound" begin
    rng = Xoshiro(139)
    certain = Dict(Float32 => 0, Float64 => 0)
    for T in (Float32, Float64), _ = 1:60
        draw(k) = T(k == 4 ? 0 : ldexp(2rand(rng) - 1, rand(rng, -20:20)))
        stack = [(H._bounded(x), Q(x)) for x in map(draw, 1:4)]
        for _ = 1:6
            (a, A), (b, B) = rand(rng, stack), rand(rng, stack)
            operation = rand(rng, (+, -, *, /))
            operation === (/) && iszero(B) && continue
            result, value = operation(a, b), operation(A, B)
            H._bounded_decided(result) && @test abs(exactly(result) - value) <= Q(result.error)
            rounded, sure = H._bounded_round(T, result)
            sure && @test rounded === H._from_exact(T, value)
            H._bounded_nonpositive(result) && @test value <= 0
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
    half, doubt = H._bounded(1 // big(2)), third - third
    @test H._bounded_round(Float64, half - half) == (0.0, true)
    @test H._bounded_round(Float64, doubt) == (0.0, false)
    @test H._bounded_nonpositive(half - half)
    @test H._bounded_nonpositive(-third)
    @test !H._bounded_nonpositive(doubt)
    # A value in the middle of two numbers is certain only if it is exact.
    middle = H._bounded(2.0^-53)
    @test H._bounded_round(Float64, H._bounded(1.0) + middle) == (1.0, true)
    @test H._bounded_round(Float64, H._bounded(1 + 2.0^-52) + middle) == (1 + 2.0^-51, true)
    @test H._bounded_round(Float32, H._bounded(1 + 2.0^-24)) == (1.0f0, true)
    @test !last(H._bounded_round(Float64, third * H._bounded(3.0) + middle))
    # Numbers beyond 2^±900 and quotients by a doubtful zero are left to other arithmetic.
    big_one = H._bounded(2.0^500)
    for x in (
        H._bounded(2.0^901),
        H._bounded(2.0^-901),
        # Both values round to zero, but multiplying either by 2^900 recovers a normal number.
        H._bounded(1 // big(2)^1076),
        H._bounded(-1 // big(2)^1076),
        H._bounded(NaN),
        H._bounded(big(2) // 1 * big(2)^1000),
        big_one * big_one,
        H._bounded(0.0) * H._bounded(Inf),
        big_one / H._bounded(2.0^-500),
        third / doubt,
    )
        @test !H._bounded_decided(x)
        @test !last(H._bounded_round(Float64, x))
    end
    @test (half - half) / third === H._bounded(0.0)
    @test H._bounded(-0.0) + H._bounded(-0.0) === H._bounded(0.0)
end

@testset "A formula is rounded once, $T" for T in (Float32, Float64)
    third = H._PreparedRational(Q(1, 3))
    rounded(formula, nearest = true) = H._round_once(formula, T, nearest)
    # Julia converts a fraction to the nearest number. In turn the values are ordinary, zero,
    # halfway between two numbers, subnormal and beyond the largest number.
    tiny, tie = nextfloat(zero(T)), 1 + eps(T)
    for (a, b, c) in ((3, 1, 7), (5, 5, 3), (tie, -tie * eps(T) / 2, 1), (tiny, -tiny, 4)),
        nearest in (true, false)

        a, b, c = T.((a, b, c))
        @test rounded(n -> (n(a) - n(b)) / n(c), nearest) === T((Q(a) - Q(b)) / Q(c))
        @test rounded(n -> n(a) * n(third), nearest) === T(Q(a) / 3)
        @test H._implicit_pic_mean_value(a, b) === T((Q(a) + Q(b)) / 2)
    end
    @test rounded(n -> n(floatmax(T)) * n(floatmax(T))) == Inf
    # A zero midpoint is common in unperturbed transverse components.
    @test H._implicit_pic_mean_value(-zero(T), -zero(T)) === zero(T)
    @test H._implicit_pic_mean_value(tiny, -tiny) === zero(T)
    @test allocations(H._implicit_pic_mean_value, zero(T), zero(T)) == 0
    # Flushing a nonzero sum to zero must still use the exact result.
    @test without_subnormals(() -> H._implicit_pic_mean_value(tiny, tiny)) === tiny
    @test H._implicit_pic_mean_value(floatmax(T), floatmax(T)) === floatmax(T)
end

@testset "Long integers times a factor are rounded once, $T" for T in (Float32, Float64)
    rng, lead, sure = Xoshiro(10), BigInt(), 0
    # The integers have up to 300 digits of base two. Powers of two bring their products with
    # factors far below the range of T close to one, or below or above that range.
    for _ = 1:60, shift in (0, -140, 140, -1060, 1060)
        x = rand(rng, (-1, 1)) * rand(rng, big(0):(big(2)^rand(rng, (3, 60, 119, 121, 300))))
        exact = big(rand(rng, 1:1000)) // (3 * big(2)^1500)
        factor = H._PreparedFactor(exact)
        power = 1500 + shift - ndigits(x; base = 2)
        product = H._bounded_product(x, factor, power, lead)
        value = x * exact * Q(2)^power
        H._bounded_decided(product) && @test abs(exactly(product) - value) <= Q(product.error)
        sure += H._bounded_decided(product)
        for nearest in (true, false)
            @test H._round_product(T, x, factor, power, nearest, lead) === T(value)
        end
    end
    # Only the products beyond 2^±900 are left to the exact numbers.
    @test sure >= 180
end

@testset "Quotients are ordered by their exact values, $T" for T in (Float32, Float64)
    rng, equal = Xoshiro(7), 0
    for _ = 1:200
        a, b = 1 .+ rand(rng, T, 2)
        # Neighbors of both numbers, whose quotients often round alike.
        c, d = a + rand(rng, -2:2) * eps(T), b + rand(rng, -2:2) * eps(T)
        @test H._quotient_less(a, b, c, d) == (Q(a) / Q(b) < Q(c) / Q(d))
        equal += a / b == c / d
    end
    @test equal >= 10
    @test H._quotient_less(zero(T), one(T), nextfloat(zero(T)), floatmax(T))
    @test !H._quotient_less(floatmax(T), T(1 / 4), floatmax(T), T(1 / 2))
end

@testset "Roots are rounded up to the digits of $T" for T in (Float32, Float64)
    rng, number = Xoshiro(8), H._BoundedNumber()
    @test H._bounded_root_up(T, number(0.0)) === 0.0
    for _ = 1:50
        a, b = 1 + rand(rng), exp(randn(rng))
        root = H._bounded_root_up(T, number(a) / number(b))
        # It is the smallest number of T whose square is not smaller.
        @test root == T(root)
        @test Q(prevfloat(T(root)))^2 < Q(a) / Q(b) <= Q(root)^2
    end
    # No bound can tell whether an exact root has to be rounded up.
    @test isnan(H._bounded_root_up(T, number(9.0) / number(4.0)))
end

@testset "Roots are rounded to the nearest number of $T" for T in (Float32, Float64)
    rng, exact, fast = Xoshiro(9), H._ExactNumber(), H._BoundedNumber()
    for _ = 1:50
        a, b = 1 + rand(rng), exp(8randn(rng))
        root = H._formula_root(fast, T, fast(a) / fast(b))
        square = Q(a) / Q(b)
        @test exactly(root) == H._formula_root(exact, T, square)
        # The middles between the root and its neighbors enclose the exact root.
        near = T(first(root.value))
        low, high = (Q(prevfloat(near)) + Q(near)) / 2, (Q(nextfloat(near)) + Q(near)) / 2
        @test low^2 <= square <= high^2
    end
    @test exactly(H._formula_root(fast, T, fast(9.0) / fast(4.0))) == 3 // 2
    # A root in the middle of two numbers, and values without a certain sign.
    middle = fast(1.0) + fast(Float64(eps(T))) / fast(2.0)
    third = fast(1.0) / fast(3.0)
    for x in (middle * middle, third - third, -third, fast(0.0))
        @test !H._bounded_decided(H._formula_root(fast, T, x))
    end
end

@testset "Certified values are compared and wrapped like exact ones" begin
    exact, fast = H._ExactNumber(), H._BoundedNumber()
    third = fast(1.0) / fast(3.0)
    @test H._formula_less(fast, third, fast(0.5))
    @test !H._formula_less(fast, fast(0.5), third)
    for (a, b) in ((third, third), (fast(1.0), fast(1.0)), (H._BOUNDED_UNDECIDED, third))
        @test !H._formula_less(fast, a, b)
    end
    for x in (0.25, 7.75, 8.25, -0.25, -17.5, 2.0^40 + 0.5)
        wrapped = H._formula_mod(fast, fast(x), fast(8.0))
        @test H._bounded_decided(wrapped)
        @test exactly(wrapped) == H._formula_mod(exact, exact(x), exact(8.0)) == mod(x, 8)
    end
    # Places next to the ends of the period are left to the exact numbers.
    for x in (-(2.0^-60), 0.0, 8 - 2.0^-50, 8.0, 16.0)
        @test !H._bounded_decided(H._formula_mod(fast, fast(x), fast(8.0)))
    end
end

@testset "Quotients enter a sum with a hundred bits" begin
    values = [(1.0, 3.0), (-2.0, 7.0), (1e-320, 3.0), (5.0, 11.0)]
    for nearest in (true, false)
        total = H._ExactProductSum()
        foreach(((a, b),) -> H._add_short!(total, n -> n(a) / n(b), nearest), values)
        @test abs(H._exact_rational(total) - sum(((a, b),) -> Q(a) / Q(b), values)) <= 2.0^-100
        @test ispow2(denominator(H._exact_rational(total)))
    end
    huge(number) = number(1e300) * number(1e300)
    @test_throws "must be finite" H._add_short!(H._ExactProductSum(), huge, true)
end
