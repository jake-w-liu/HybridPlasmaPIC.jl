# Rational arithmetic and its single rounding to a stored number.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const Q = Rational{BigInt}
const MODES = (RoundNearest, RoundUp, RoundDown, RoundToZero, RoundFromZero)
power(e) = Q(2)^e
# MPFR rounds a number with 4000 bits, which is enough to see on which side of a tie it lies.
wide(f) = setprecision(f, BigFloat, 4000)
rounded(T, x::BigFloat, mode = RoundNearest) =
    T === BigFloat ? BigFloat(x, mode; precision = precision(BigFloat)) : T(x, mode)
rounded(T, x::Q, mode = RoundNearest) = rounded(T, wide(() -> BigFloat(x)), mode)

# Numbers at a tie and close to it, at both ends of the range and beyond them.
function hard_cases(::Type{T}) where {T}
    u, f, m, e = Q(nextfloat(zero(T))), Q(floatmin(T)), Q(floatmax(T)), Q(eps(T))
    ulp = m - Q(prevfloat(floatmax(T)))
    ties = [u / 2, 3u / 2, f - u / 2, 1 + e / 2, 1 + 3e / 2, 1 - e / 4, 2 - e / 2, m + ulp / 2]
    near = [tie * (1 + s * power(-k)) for tie in ties for s in (-1, 1) for k in (70, 1200)]
    others = Q[0, u, f, m, 1//3, 10^30//7, power(-3)*m, u^3, m^3, power(5000)]
    return [ties; near; others]
end

@testset "A rational is rounded once to the nearest number, $T" for T in (Float16, Float32, Float64)
    cases = hard_cases(T)
    for x in [cases; -cases[1:end-10]]
        expected = rounded(T, x)
        @test H._from_exact(T, x) === expected
        @test H._from_exact(T, x / 8, Int128(3)) == expected
        @test signbit(H._from_exact(T, x)) == (x < 0)
    end
    # Rounding twice would give another result.
    @test H._from_exact(T, 1 + Q(eps(T)) / 2 + power(-1200)) == nextfloat(one(T))
    for x in T[0, -0.0, 0.75, -640, nextfloat(zero(T)), floatmax(T)]
        exact = H._exact_rational(x)
        @test exact == Q(x) && isone(gcd(numerator(exact), denominator(exact)))
    end
    @test H._exact_rational(T(-Inf)) == -1 // big(0)
    @test_throws ArgumentError H._exact_rational(T(NaN))
end

@testset "A scaled integer or ratio is rounded once, $T" for T in (Float32, Float64)
    p, lowest = precision(T), exponent(nextfloat(zero(T)))
    tie = Int128(2)^(p + 1) + 1
    integers = (Int128(0), Int128(5), tie, tie + 2, -tie, typemin(Int128), typemax(Int128))
    powers = (-3, 40, exponent(floatmax(T)), (lowest .- (p + 1, p, 127, 300))...)
    for n in integers, e in powers, d in (UInt64(1), UInt64(37), typemax(UInt64))
        @test H._from_exact(T, n, d, e) == rounded(T, n * power(e) / d)
        isone(d) && @test H._from_exact(T, n, e) == rounded(T, n * power(e))
    end
    halves = (2 * Int128(2)^p - 1, exponent(floatmax(T)) - p)
    @test H._from_exact(T, halves...) == H._from_exact(T, halves[1], UInt64(1), halves[2]) == Inf
    @test_throws "denominator must be positive" H._from_exact(T, Int128(1), UInt64(0), 0)
end

const FORMATS = (Float16, Float32, Float64, BigFloat)
@testset "A square root is rounded once in every mode, $T" for T in FORMATS
    setprecision(BigFloat, 90) do
        cases = hard_cases(T === BigFloat ? Float64 : T)
        T === BigFloat && append!(cases, [1 + power(-90), 1 + 3power(-90), 1 + power(-90) / 3])
        for x in cases, mode in MODES, negative in (false, true)
            expected = rounded(T, negative ? -x : x, mode)
            root = H._sqrt_from_exact(T, x^2 * power(-14), Int128(14), mode, negative)
            @test root == expected
            @test signbit(root) == negative
        end
        for x in (Q(2), Q(1, 3), Q(5, 7) * power(-301))
            @test H._sqrt_from_exact(T, x) == rounded(T, wide(() -> sqrt(BigFloat(x))))
        end
        # Only the parity of an enormous power matters.
        far = Int128(typemax(Int64)) * 4
        @test H._sqrt_from_exact(T, Q(2), far, RoundToZero, true) == -floatmax(T)
        @test H._sqrt_from_exact(T, Q(2), -far, RoundUp, false) == nextfloat(zero(T))
        @test_throws DomainError H._sqrt_from_exact(T, Q(-1))
    end
end

@testset "A BigFloat follows the precision and the rounding of the caller" begin
    stored = wide(() -> BigFloat(2)^-300 * (1 + BigFloat(2)^-3000))
    for mode in (RoundNearest, RoundUp, RoundDown), x in (Q(1, 3), Q(-2, 3), 1 + power(-90))
        setprecision(BigFloat, 90) do
            setrounding(BigFloat, mode) do
                @test H._from_exact(BigFloat, x) == rounded(BigFloat, x, mode)
                @test H._from_exact(BigFloat, x / 4, Int128(2)) == rounded(BigFloat, x, mode)
                @test iszero(H._from_exact(BigFloat, Q(0)))
                @test H._exact_rational(stored) == power(-300) * (1 + power(-3000))
            end
        end
    end
end

@testset "A ratio can fit the MPFR exponent range when its operands do not" begin
    # The ratio exceeds one by less than half an ulp at 90 bits.
    x = (power(260) + 1) / (power(260) - 1)
    limit = Base.MPFR.get_emax()
    try
        Base.MPFR.set_emax!(128)
        setprecision(BigFloat, 90) do
            for mode in MODES, s in (-1, 1)
                setrounding(BigFloat, mode) do
                    away = mode === RoundFromZero || mode === (s < 0 ? RoundDown : RoundUp)
                    unit = one(BigFloat)
                    target = s * (away ? nextfloat(unit) : unit)
                    @test H._from_exact(BigFloat, s * x) == target
                end
            end
        end
    finally
        Base.MPFR.set_emax!(limit)
    end
end

@testset "a + b/sqrt(c) is rounded once although both parts nearly cancel" begin
    root(T, x...) = H._round_inverse_root_sum(T, map(Q, x)..., "the sum")
    cases = ((-1, 1, 1 - Q(0.6)^2), (0.1, -0.7, 0.3), (-0.7, 0.1, 0.3), (3, 1, 2), (0, -1, 3))
    for T in (Float32, Float64), (a, b, c) in cases
        expected = wide(() -> BigFloat(Q(a)) + BigFloat(Q(b)) / sqrt(BigFloat(Q(c))))
        @test root(T, a, b, c) == rounded(T, expected)
    end
    # The first part differs from the square root of two by less than 1e-40.
    close = Q(wide(() -> round(sqrt(big(2.0)) * big(10.0)^40) / big(10.0)^40))
    expected = wide(() -> BigFloat(close) - 2 / sqrt(BigFloat(2)))
    @test root(Float64, close, -2, 2) == Float64(expected)
    @test root(Float64, 1.5, 0, 2) == 1.5
    @test root(Float64, 1, -2, 4) == 0
    check_inputs(
        "the sum needs a positive squared denominator" => () -> root(Float64, 1, 1, 0),
        "the sum is outside its materialized range" => () -> root(Float32, 1e300, 0, 1),
        "the sum is outside its materialized range" => () -> root(Float32, 0, 1e300, 1),
        "the sum is outside its materialized range" => () -> root(Float32, 1e300, 1, 2),
    )
end

@testset "Small root sums stay small as the MPFR exponent range grows" begin
    limits = Base.MPFR.get_emin(), Base.MPFR.get_emax()
    try
        setprecision(BigFloat, 90) do
            args = (BigFloat, Q(1), Q(1), Q(2), "root")
            target = rounded(BigFloat, wide(() -> 1 + inv(sqrt(BigFloat(2)))))
            bytes = map((256, 1 << 22)) do width
                Base.MPFR.set_emin!(-width)
                Base.MPFR.set_emax!(width)
                @test H._round_inverse_root_sum(args...) == target
                allocations(H._round_inverse_root_sum, args...)
            end
            @test last(bytes) <= 4first(bytes)
            for mode in MODES, s in (-1, 1)
                setrounding(BigFloat, mode) do
                    target = BigFloat(s) / 3
                    root(a, b) = H._round_inverse_root_sum(BigFloat, Q(a), Q(b), Q(9), "root")
                    @test root(0, s) == root(s, -2s) == target
                end
            end
        end
    finally
        Base.MPFR.set_emin!(limits[1])
        Base.MPFR.set_emax!(limits[2])
    end
end

@testset "Root sum floors across cancellation and IEEE midpoints" begin
    for T in (Float16, Float32, Float64), x in hard_cases(T), direction in (-1, 1)
        # Make the exact sum x with either sign of the radical, including
        # very small differences between order-one operands.
        y = direction * x
        for a in (Q(7, 11), Q(-7, 11))
            expected = rounded(T, y)
            c = Q(25, 49)
            b = (y - a) * Q(5, 7)
            if isfinite(expected)
                @test H._round_inverse_root_sum(T, a, b, c, "root") === expected
            else
                @test_throws "root is outside its materialized range" H._round_inverse_root_sum(
                    T,
                    a,
                    b,
                    c,
                    "root",
                )
            end
        end
    end
end

@testset "A sum of two scaled integers is compared with a third" begin
    numbers = ((0, 0), (1, 0), (3, -1), (1, 90), (5, 88), (1, -90), (7, -3))
    scaled((n, e)) = (BigInt(n), Int128(e))
    value((n, e)) = n * power(e)
    for a in numbers, b in numbers, c in numbers
        order = H._compare_scaled_sum(scaled(a)..., scaled(b)..., scaled(c)...)
        @test sign(order) == sign(cmp(value(a), value(b) + value(c)))
    end
end

@testset "Rationals keep a chosen number of digits" begin
    for x in (Q(2), Q(1, 3), Q(10)^90 + 1 // 7, 5 // Q(3)^200), bits in (24, 106)
        unit = power(1 - bits)
        root, short = H._rational_sqrt(x, bits), H._round_significant(x, bits)
        # Half a unit in the last of the digits is at most this large.
        @test (root * (1 - unit / 2))^2 <= x <= (root * (1 + unit / 2))^2
        @test abs(short - x) <= x * unit / 2
        @test H._round_significant(-x, bits) == -short
        @test x * (1 - unit) <= H._round_significant(x, bits; down = true) <= x
        for (mode, order) in ((RoundDown, <=), (RoundUp, >=))
            root = H._scaled_positive_rational_root(Float32, x * power(3000), mode)
            @test order(root^2, x * power(3000))
            @test abs(root^2 / (x * power(3000)) - 1) <= 4eps(Float32)
        end
    end
    @test H._rational_sqrt(Q(9, 16), 106) == 3 // 4
    @test H._round_significant(Q(0), 24) == 0
    # The unselected number stays, and the largest of the others takes what they lose.
    values = Q[1//3, 1//7, 1//11, 5//9]
    shorter = H._shorten_conservatively!(copy(values), [true, true, true, false], 24)
    @test shorter[2:4] == [H._round_significant.(values[2:3], 24; down = true); 5 // 9]
    @test sum(shorter) == sum(values)
    @test H._shorten_conservatively!(copy(values), falses(4), 24) == values
    check_inputs(
        "square root requires a positive" => () -> H._rational_sqrt(Q(0), 24),
        "square root requires a positive" =>
            () -> H._scaled_positive_rational_root(Float64, Q(0), RoundUp),
    )
end

@testset "A sine and a cosine are moved onto the unit circle" begin
    for angle in (0.0, 0.3, 1.5, 1.7, 3.1, -0.4, -2.5)
        s, c = H._exact_unit_circle(sincos(angle)...)
        @test s^2 + c^2 == 1
        @test abs(s - Q(sin(angle))) <= 2eps()
        @test abs(c - Q(cos(angle))) <= 2eps()
    end
end

# Random factors of the whole range, zeros and the ends of the range.
function factors(rng, ::Type{T}, count) where {T}
    u, m = nextfloat(zero(T)), floatmax(T)
    edges = T[0, -0.0, u, -u, floatmin(T), m, -m, 1]
    range = exponent(u):exponent(m)
    ordinary() = ldexp(2rand(rng, T) - 1, rand(rng, range))
    return [rand(rng, Bool) ? rand(rng, edges) : ordinary() for _ = 1:count]
end

@testset "Sums of products are exact, $T" for T in (Float16, Float32, Float64)
    rng = Xoshiro(137)
    # So many products fill the carry reserve of the fixed storage.
    x, y, z = ntuple(_ -> factors(rng, T, 700), 3)
    for flush in (false, true)
        pair, triple = H._ExactProductSum(), H._ExactTripleSum()
        add() =
            for (a, b, c) in zip(x, y, z)
                H._add_product!(pair, a, b)
                H._add_product!(triple, a, b, c)
            end
        flush ? without_subnormals(add) : add()
        @test H._exact_rational(pair) == sum(Q.(x) .* Q.(y))
        @test H._exact_rational(triple) == sum(Q.(x) .* Q.(y) .* Q.(z))
        flush && @test iszero(H._exact_rational(H._reset_product_sum!(pair)))
    end
    pair, triple = H._ExactProductSum(), H._ExactTripleSum()
    @test_throws "requires finite" H._add_product!(pair, T(Inf), one(T))
    @test_throws "requires finite" H._add_product!(triple, one(T), one(T), T(NaN))
end

@testset "Signed factors through the C long boundary" begin
    x, y, scratch = BigInt(), BigInt(), BigInt()
    cases = Int64[
        typemin(Int64),
        -(1 << 53)+1,
        -(1 << 32)-1,
        -(1 << 31)-1,
        -(1 << 31),
        -1,
        0,
        1,
        (1<<31)-1,
        1<<31,
        (1<<32)-1,
        1<<32,
        (1<<53)-1,
        typemax(Int64),
    ]
    for a in cases, b in cases
        @test H._set_int64!(x, a) == a
        @test H._mul_int64!(y, x, b) == widemul(a, b)
        @test H._mul_int64!(x, x, b, scratch) == widemul(a, b)
    end
end

@testset "Sums of integers with powers of two are exact" begin
    rng = Xoshiro(139)
    total, exact, term = H._DyadicSum(), Q(0), BigInt()
    for k = 1:60
        value, factor, e = k == 9 ? 0 : rand(rng, Int64), rand(rng, Int64), rand(rng, -200:200)
        H._mul_int64!(term, H._set_int64!(term, value), factor)
        H._dyadic_add!(total, term, e)
        exact += Q(value) * factor * power(e)
        @test H._exact_rational(total) == exact
    end
end

@testset "Energies and momenta of markers are exact, $T" for T in (Float32, Float64, BigFloat)
    rng = Xoshiro(140)
    draw() = T(ldexp(2rand(rng, Float32) - 1, rand(rng, -70:70)))
    species = map((T(3) / 7, zero(T), -T(2)), (40, 1, 0)) do mass, count
        ps = ParticleSet{2,T}(count; m = mass)
        foreach(a -> map!(_ -> draw(), a, a), (ps.v..., ps.weight))
        ps
    end
    # A marker without weight has no share, even when its velocity overflowed.
    species[1].weight[7], species[1].v[2][7] = 0, T(Inf)
    share(ps, p, c, k) = Q(ps.m) * Q(ps.weight[p]) * Q(ps.v[c][p])^k
    marked = [(ps, p) for ps in species for p in eachindex(ps.weight) if !iszero(ps.weight[p])]
    @test H._momentum_rational(species) == ntuple(c -> sum(m -> share(m..., c, 1), marked), 3)
    @test H._kinetic_energy_rational(species) == sum(share(m..., c, 2) for m in marked, c = 1:3) / 2
    a, b = ntuple(_ -> ntuple(_ -> [draw() for _ = 1:4, _ = 1:2], 3), 2)
    @test H._exact_array_dot(a, b) == sum(c -> sum(Q.(a[c]) .* Q.(b[c])), 1:3)
end

@testset "Sums of stored numbers are exact, $T" for T in (Float16, Float32, Float64)
    u, m = nextfloat(zero(T)), floatmax(T)
    for values in (T[], T[0.1], T[0.1, 0.1, 0.1], T[0, -0.0], T[0.1, 0, -3, 0.7, 640], T[u, 2u, -u])
        @test H._exact_float_sum(values) == sum(Q, values; init = Q(0))
    end
    # Numbers of very different size need wider integers. Runs of equal ones are added together.
    for values in (T[m, m, m, u, -m], T[1, u, u, 0], T[u, m, m])
        @test H._exact_float_sum(values) == sum(Q, values)
    end
    for values in (T[u], T[0, u], T[u, u, -u], T[1, -1, u], T[m, u, -m])
        expected = sum(Q, values)
        @test without_subnormals(() -> H._exact_float_sum(values)) == expected
    end
    @test_throws "requires finite" H._exact_float_sum(T[Inf, 1])
    @test_throws "requires finite" H._exact_float_sum(T[1, NaN])
end

@testset "The largest difference of two arrays is exact, $T" for T in (Float32, Float64)
    # The first two differences round to the same number.
    a, b = T[1, 1, 3, 2], T[-eps(T)/8, -eps(T)/4, 3, 2.5]
    for order in (1:4, 4:-1:1), (x, y) in ((a[order], b[order]), (b[order], a[order]))
        @test H._exact_max_difference(x, y) == 1 + Q(eps(T)) / 4
        @test without_subnormals(() -> H._exact_max_difference(x, y)) == 1 + Q(eps(T)) / 4
    end
    @test H._exact_max_difference(a, a) == 0
    # Here the difference of two numbers is too large to be stored.
    @test H._exact_max_difference(T[floatmax(T), 1], T[-floatmax(T), 0]) == 2 * Q(floatmax(T))
    u = nextfloat(zero(T))
    @test without_subnormals(() -> H._exact_max_difference(T[u, 0], T[-u, 0])) == 2 * Q(u)
end

@testset "The largest sum of an array and a multiple of another is exact, $T" for T in
                                                                                  (Float32, Float64)
    # The first two sums round to the same number, and the third is a little smaller.
    a, b, h = T[1, -1, 1, 0], T[eps(T)/8, -eps(T)/4, -eps(T), 0], T(1 / 2)
    for order in (1:4, 4:-1:1)
        @test H._exact_max_combination(a[order], h, b[order]) == 1 + Q(eps(T)) / 8
        repeated() = H._exact_max_combination(a[order], h, b[order])
        @test without_subnormals(repeated) == 1 + Q(eps(T)) / 8
    end
    @test H._exact_max_combination(zeros(T, 2), h, zeros(T, 2)) == 0
    # The multiple is too large to be stored.
    @test H._exact_max_combination(T[0, 1], T(4), T[floatmax(T), 0]) == 4 * Q(floatmax(T))
    # The product is smaller than the smallest number.
    u = nextfloat(zero(T))
    @test H._exact_max_combination(T[0, 0], h, T[u, 0]) == Q(u) / 2
end
