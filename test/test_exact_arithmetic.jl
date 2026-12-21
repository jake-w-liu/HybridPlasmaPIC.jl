using HybridPlasmaPIC
using Random
using Test

@testset "Exact fallback conversions" begin
    dyadic(e) = e >= 0 ? (BigInt(1) << e) // BigInt(1) : BigInt(1) // (BigInt(1) << -e)

    # Certify the output's rounding cell with exact inequalities. This oracle
    # uses neither the production integer quotient nor Rational-to-float casts.
    function check_hardware(::Type{T}, exact) where {T}
        actual = HybridPlasmaPIC._from_exact(T, exact)
        U = T === Float16 ? UInt16 : T === Float32 ? UInt32 : UInt64
        overflow = Rational{BigInt}(floatmax(T)) + dyadic(exponent(floatmax(T)) - precision(T))
        if isinf(actual)
            @test abs(exact) >= overflow
        else
            value = Rational{BigInt}(actual)
            previous, following = prevfloat(actual), nextfloat(actual)
            lower_neighbor =
                isfinite(previous) ? Rational{BigInt}(previous) : -dyadic(exponent(floatmax(T)) + 1)
            upper_neighbor =
                isfinite(following) ? Rational{BigInt}(following) :
                dyadic(exponent(floatmax(T)) + 1)
            lower, upper = (lower_neighbor + value) / 2, (value + upper_neighbor) / 2
            even = iseven(reinterpret(U, actual))
            @test lower < exact < upper || (even && (exact == lower || exact == upper))
        end
        @test signbit(actual) == (exact < 0)
    end

    # Each IEEE format has its own boundaries, so all three formats are kept.
    rng = MersenneTwister(821)
    for T in (Float16, Float32, Float64)
        emin, emax, p = exponent(floatmin(T)), exponent(floatmax(T)), precision(T)
        tiny = dyadic(emin - p + 1)
        cases = Rational{BigInt}[0//1]
        for e in (emin - p + 1, emin - 1, emin, -1, 0, 1, emax - 1, emax)
            value = ldexp(one(T), e)
            previous, following =
                Rational{BigInt}(prevfloat(value)), Rational{BigInt}(nextfloat(value))
            exact = Rational{BigInt}(value)
            for (a, b) in ((previous, exact), (exact, following))
                midpoint, gap = (a + b) / 2, b - a
                for bits in (2, 1200), direction in (-1, 0, 1), sign in (-1, 1)
                    delta = gap / (BigInt(1) << bits)
                    push!(cases, sign * (midpoint + direction * delta))
                    push!(cases, sign * (midpoint + direction * delta / 3))
                end
            end
        end
        overflow = Rational{BigInt}(floatmax(T)) + dyadic(emax - p)
        for midpoint in (tiny / 2, dyadic(emin) - tiny / 2, overflow),
            delta in (tiny / 8, tiny / (BigInt(1) << 1200)),
            direction in (-1, 0, 1),
            sign in (-1, 1)

            push!(cases, sign * (midpoint + direction * delta))
        end
        midpoint = 1 + Rational{BigInt}(eps(one(T))) / 2
        for sign in (-1, 1), direction in (-1, 0, 1)
            push!(cases, sign * (midpoint + direction * tiny))
        end
        for _ = 1:50
            n, d = BigInt(rand(rng, Int128)), BigInt(rand(rng, UInt128)) + 1
            push!(cases, (n // d) * dyadic(rand(rng, (emin-p-50):(emax+50))))
        end
        # Hardware results must not depend on, or disturb, the BigFloat context.
        for bits in (16, 2048), mode in (RoundNearest, RoundDown, RoundUp, RoundToZero)
            setprecision(bits) do
                setrounding(BigFloat, mode) do
                    for exact in cases
                        check_hardware(T, exact)
                    end
                    @test precision(BigFloat) == bits
                    @test rounding(BigFloat) == mode
                end
            end
        end
    end
end

@testset "Stored values convert to rationals in lowest terms" begin
    H = HybridPlasmaPIC
    for T in (Float16, Float32, Float64)
        u, f, m = nextfloat(zero(T)), floatmin(T), floatmax(T)
        for x in T[0, -0.0, 1, -3, 0.75, -0.375, 640, u, -f, prevfloat(f), m, -eps(T)]
            q = H._exact_rational(x)
            @test q == Rational{BigInt}(x) && denominator(q) > 0
            @test isone(gcd(numerator(q), denominator(q)))
        end
        @test H._exact_rational(-T(Inf)) == Rational{BigInt}(-T(Inf))
    end
end

@testset "Exact sums of stored products" begin
    H, Q = HybridPlasmaPIC, Rational{BigInt}
    rng = Xoshiro(137)
    for T in (Float16, Float32, Float64)
        u, f, m = nextfloat(zero(T)), floatmin(T), floatmax(T)
        lowest, highest = exponent(u), exponent(m)
        edges = T[u, -u, f, -f, m, -m, ldexp(one(T), highest), 1, -0.0]
        draw() =
            rand(rng, Bool) ? rand(rng, edges) : ldexp(2rand(rng, T) - 1, rand(rng, lowest:highest))
        for count in (0, 1, 2, 40), _ = 1:20
            total, exact = H._ExactProductSum(), zero(Q)
            for k = 1:count
                x, y = draw(), draw()
                H._add_product!(total, x, y)
                exact += Q(x) * Q(y)
                k == count ÷ 2 && H._carry_products!(total)
            end
            @test H._exact_rational(total) == exact
        end
        cancelled = H._ExactProductSum()
        foreach(x -> H._add_product!(cancelled, x, m), (m, u, -m, -u))
        @test iszero(H._exact_rational(cancelled))
        @test_throws ArgumentError H._add_product!(cancelled, T(Inf), one(T))
    end
end

@testset "Exact sums of three stored factors" begin
    H, Q = HybridPlasmaPIC, Rational{BigInt}
    rng = Xoshiro(138)
    for T in (Float32, Float64)
        lowest, highest = exponent(nextfloat(zero(T))), exponent(floatmax(T))
        # Ordinary factors use split products. Extreme ones need the wider sum.
        for range in (-9:9, lowest:highest), _ = 1:20
            total, exact = H._ExactTripleSum(), zero(Q)
            for _ = 1:30
                x, y, z = ntuple(_ -> ldexp(2rand(rng, T) - 1, rand(rng, range)), 3)
                rand(rng, 1:8) == 1 && (y = zero(T))
                H._add_product!(total, x, y, z)
                exact += Q(x) * Q(y) * Q(z)
            end
            @test H._exact_rational(total) == exact
        end
        @test_throws ArgumentError H._add_product!(H._ExactTripleSum(), one(T), one(T), T(NaN))
        @test_throws ArgumentError H._add_product!(H._ExactTripleSum(), T(Inf), one(T), one(T))
    end
end

@testset "Exact product sums in every floating-point mode" begin
    H, Q = HybridPlasmaPIC, Rational{BigInt}
    # The first product overflows by less than one unit in the last place, so it rounds
    # to floatmax toward zero or downward. Subnormal factors read as zero when flushed.
    large, small = ldexp(1 + eps(), 512), nextfloat(0.0)
    wide = (
        (large, large, 3.0),
        (floatmax(Float64), 1.0, 0.5),
        (small, ldexp(1.0, 1000), 3.0),
        (ldexp(1 + eps(), -450), ldexp(1 + 2eps(), -450), -1.0),
        (1 + eps(), 1 - eps() / 2, small),
    )
    narrow = (
        (1.0f0 + eps(1.0f0), 1.0f0 - eps(1.0f0) / 2, nextfloat(0.0f0)),
        (floatmax(Float32), 2.0f0, nextfloat(0.0f0)),
        (nextfloat(0.0f0), floatmax(Float32), 3.0f0),
    )
    exact(cases) = (
        sum(c -> Q(c[1]) * Q(c[2]), cases),
        sum(c -> Q(c[1]) * Q(c[2]) * Q(c[3]), cases),
    )
    function sums(cases)
        pair, triple = H._ExactProductSum(), H._ExactTripleSum()
        for (x, y, z) in cases
            H._add_product!(pair, x, y)
            H._add_product!(triple, x, y, z)
        end
        return pair, triple
    end
    for cases in (wide, narrow)
        expected = exact(cases)
        sums(cases) # Warm before changing hardware controls.
        for mode in (RoundNearest, RoundToZero, RoundUp, RoundDown), flush in (false, true)
            saved, zeros = Base.Rounding.rounding_raw(Float64), get_zero_subnormals()
            pair, triple = try
                Base.Rounding.setrounding_raw(Float64, Base.Rounding.to_fenv(mode))
                set_zero_subnormals(flush)
                sums(cases)
            finally
                Base.Rounding.setrounding_raw(Float64, saved)
                set_zero_subnormals(zeros)
            end
            @test (H._exact_rational(pair), H._exact_rational(triple)) == expected
        end
    end
end

@testset "Exact particle and field sums in $T" for T in (Float32, Float64, BigFloat)
    H, Q = HybridPlasmaPIC, Rational{BigInt}
    rng = Xoshiro(139)
    for range in (-9:9, -70:70), count in (0, 1, 40)
        draw() = T(ldexp(2rand(rng, Float32) - 1, rand(rng, range)))
        sets = map((T(3) / 7, zero(T), -T(2))) do mass
            ps = ParticleSet{2,T}(count; m = mass)
            foreach(a -> map!(_ -> draw(), a, a), (ps.v..., ps.weight))
            ps
        end
        # A marker without weight has no share, even when its velocity overflowed.
        if count == 40
            sets[1].weight[7] = 0
            sets[1].v[2][7] = T(Inf)
        end
        marked = [(ps, p) for ps in sets for p = 1:count if !iszero(ps.weight[p])]
        share(ps, p, c, power) = Q(ps.m) * Q(ps.weight[p]) * Q(ps.v[c][p])^power
        momentum = ntuple(c -> sum(((ps, p),) -> share(ps, p, c, 1), marked; init = Q(0)), 3)
        energy = sum(((ps, p),) -> sum(c -> share(ps, p, c, 2), 1:3) / 2, marked; init = Q(0))
        @test H._momentum_rational(sets) == momentum
        @test H._kinetic_energy_rational(sets) == energy
        a, b = ntuple(_ -> ntuple(_ -> [draw() for _ = 1:count, _ = 1:2], 3), 2)
        products = sum(c -> sum(Q.(a[c]) .* Q.(b[c]); init = Q(0)), 1:3)
        @test H._exact_array_dot(a, b) == products
    end
end

@testset "In-place sums of shifted integers" begin
    H, Q = HybridPlasmaPIC, Rational{BigInt}
    rng = Xoshiro(139)
    for _ = 1:50
        total, exact, term = H._DyadicSum(), zero(Q), BigInt()
        for _ = 1:30
            value, factor = rand(rng, (Int64(0), rand(rng, Int64))), rand(rng, Int64)
            power = rand(rng, -200:200)
            H._set_int64!(term, value)
            H._mul_int64!(term, term, factor)
            exact += Q(value) * factor * Q(2)^power
            @test H._dyadic_add!(total, term, power) === total
            # The sum must not depend on the scratch integer afterwards.
            H._set_int64!(term, Int64(7))
            @test H._exact_rational(total) == exact
        end
    end
end

@testset "Rational square roots round to the nearest stored value" begin
    Q = Rational{BigInt}
    root = HybridPlasmaPIC._rational_sqrt
    @test root(Q(9, 16), 106) == 3 // 4
    @test root(Q(2)^401 * 2, 24) == Q(2)^201
    for value in (Q(2), Q(1, 3), Q(BigInt(10)^90 + 1, 7), Q(5, BigInt(3)^200)), bits in (24, 106)
        stored = root(value, bits)
        # Half a unit in the last of `bits` binary digits is at most this large.
        half = stored * Q(2)^-bits
        @test (stored - half)^2 <= value <= (stored + half)^2
    end
    @test_throws ArgumentError root(Q(0), 24)
end

@testset "Exact largest difference in $T" for T in (Float16, Float32, Float64)
    Q, largest = Rational{BigInt}, HybridPlasmaPIC._exact_max_difference
    # Differences that round alike need the exact comparison, in either order.
    a, b = T[1, 1, 3, 2], T[-eps(T)/8, -eps(T)/4, 3, 2]
    for order in ([1, 2, 3, 4], [4, 3, 2, 1])
        @test largest(a[order], b[order]) == 1 + Q(eps(T)) / 4
        @test largest(b[order], a[order]) == 1 + Q(eps(T)) / 4
    end
    @test largest(a, a) == 0
    @test largest([floatmax(T), one(T)], [-floatmax(T), zero(T)]) == 2 * Q(floatmax(T))
    # Random pairs with ties, signed zeros and subnormals match every exact difference, in
    # each rounding mode and with subnormals flushed or kept.
    rng = Xoshiro(41)
    pool = T[0, -0.0, 1, 3, nextfloat(T(1)), floatmin(T), nextfloat(zero(T)), -floatmin(T) / 4]
    pick() = rand(rng) < 0.5 ? rand(rng, pool) : T(randn(rng)) * T(2)^rand(rng, -8:8)
    for _ = 1:200
        x, y = [pick() for _ = 1:9], [pick() for _ = 1:9]
        expected = maximum(i -> abs(Q(x[i]) - Q(y[i])), eachindex(x))
        @test largest(x, y) == expected # Also warms before changing hardware controls.
        for mode in (RoundNearest, RoundToZero, RoundUp, RoundDown), flush in (false, true)
            saved, zeros = Base.Rounding.rounding_raw(Float64), get_zero_subnormals()
            found = try
                Base.Rounding.setrounding_raw(Float64, Base.Rounding.to_fenv(mode))
                set_zero_subnormals(flush)
                largest(x, y)
            finally
                Base.Rounding.setrounding_raw(Float64, saved)
                set_zero_subnormals(zeros)
            end
            @test found == expected
        end
    end
end

@testset "Bounded double-double enclosures and roundings" begin
    H, Q = HybridPlasmaPIC, Rational{BigInt}
    rng = Xoshiro(139)
    value(x) = Q(x.value[1]) + Q(x.value[2])
    operations = (H._bounded_add, H._bounded_sub, H._bounded_mul, H._bounded_div)
    exact = (+, -, *, /)
    decided = 0
    for T in (Float32, Float64), _ = 1:300
        draw() = rand(rng, 1:12) == 1 ? zero(T) : T(ldexp(2rand(rng) - 1, rand(rng, -20:20)))
        stack = [(H._bounded(x), Q(x)) for x in (draw() for _ = 1:4)]
        for _ = 1:6
            (a, A), (b, B) = rand(rng, stack), rand(rng, stack)
            k = rand(rng, 1:4)
            k == 4 && iszero(B) && continue
            result, R = operations[k](a, b), exact[k](A, B)
            # A long chain of products may leave the decided range.
            H._bounded_decided(result) && @test abs(value(result) - R) <= Q(result.error)
            rounded, certain = H._bounded_round(T, result)
            certain && (decided += 1; @test rounded === H._from_exact(T, R))
            push!(stack, (result, R))
        end
    end
    @test decided >= 3000
    # Rationals lift with their exact remainder, and only an exact zero rounds to zero.
    third = H._bounded(Q(1, 3))
    @test 0 < abs(value(third) - Q(1, 3)) <= Q(third.error) < Q(1, 3) / BigInt(2)^105
    @test H._bounded_round(Float64, third) == (1 / 3, true)
    lost = H._bounded_sub(third, H._bounded(1 / 3))
    @test !last(H._bounded_round(Float64, H._bounded_sub(lost, lost)))
    half = H._bounded(0.5)
    @test H._bounded_round(Float64, H._bounded_sub(half, half)) == (0.0, true)
    # Values beyond the decided range, and quotients by an uncertain zero, stay undecided.
    for x in (0x1p-901, 0x1p901, Inf, NaN)
        @test !H._bounded_decided(H._bounded(x))
    end
    @test !H._bounded_decided(H._bounded_mul(H._bounded(0x1p500), H._bounded(0x1p500)))
    @test !H._bounded_decided(H._bounded_div(third, H._bounded_sub(lost, lost)))
    @test !H._bounded_decided(H._bounded_mul(H._bounded(0.0), H._bounded(Inf)))
end

@testset "Inverse root sums with opposed signs" begin
    Q = Rational{BigInt}
    # Full-precision inputs make the exact comparison operands differ in size.
    cases = (
        (Q(-1), Q(1), 1 - Q(0.6)^2),
        (Q(0.1), Q(-0.7), Q(0.3)),
        (Q(-0.1), Q(0.7), Q(0.3)),
        (Q(0.7), Q(-0.1), Q(0.3)),
        (Q(-0.7), Q(0.1), Q(0.3)),
    )
    for T in (Float32, Float64), (a, b, norm2) in cases
        expected = setprecision(BigFloat, 512) do
            T(BigFloat(a) + BigFloat(b) / sqrt(BigFloat(norm2)))
        end
        @test HybridPlasmaPIC._round_inverse_root_sum(T, a, b, norm2, "test") === expected
    end
end

# BigFloat rounding cells for every mode, and stored-BigFloat conversion, are
# covered by this fixture and by test_exact_square_root.jl.
@testset "Complete BigFloat conversion in an isolated process" begin
    project = Base.active_project()
    @test project !== nothing
    fixture = joinpath(@__DIR__, "exact_bigfloat_conversion_fixture.jl")
    package = dirname(@__DIR__)
    command = `$(Base.julia_cmd()) --startup-file=no --threads=1 --project=$(dirname(project)) $fixture $package`
    log = IOBuffer()
    process = run(pipeline(ignorestatus(command); stdout = log, stderr = log))
    transcript = String(take!(log))
    success(process) || @error "BigFloat conversion fixture failed" transcript
    @test success(process)
    @test occursin("BigFloat conversion settings restored", transcript)
end
