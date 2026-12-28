using HybridPlasmaPIC, Test, Random
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
function check_continuity(T)
    rng = Xoshiro(0x147)
    tiny = nextfloat(zero(T))
    hi = floatmax(T)
    function finite()
        U = T === Float32 ? UInt32 : UInt64
        v = reinterpret(T, rand(rng, U))
        while !isfinite(v)
            v = reinterpret(T, rand(rng, U))
        end
        v
    end
    function compare(before, after, rate, h)
        inputs = (divergence = (after, zeros(T, length(rate)), rate),)
        values = (rho_np1 = after,)
        exact = maximum(abs, Q.(after) .- Q.(before) .+ Q(h) .* Q.(rate))
        actual = H._implicit_em_constraint_defects(inputs, values, before, h, true)
        @test actual == (exact, 0, 0)
        @test H._implicit_em_constraint_defects(inputs, values, before, h, false) == (0, 0, 0)
    end
    for k = 1:384
        count = rand(rng, 1:25)
        h = rand(rng, (one(T), tiny, hi, abs(finite()), T(0.375)))
        before, after, rate = ntuple(_ -> [finite() for _ = 1:count], 3)
        if k % 4 == 0
            fill!(before, zero(T))
        elseif k % 4 == 1
            after .= before
        elseif k % 4 == 2
            before .= randn(rng, T, count)
            after .= randn(rng, T, count)
            h = T(0.375)
            rate .= (before .- after) ./ h
        end
        compare(before, after, rate, h)
        compare(reverse(before), reverse(after), reverse(rate), h)
    end
    # Thousands of exact differences, then poison the last row with a tiny competing tail.
    n = 2048
    before = zeros(T, n)
    after = T.(n:-1:1)
    rate = fill(T(0.5), n)
    before[end] = -tiny
    after[end] = after[1]
    compare(before, after, rate, one(T))
    w = (divergence = (after, zeros(T, n), rate),)
    f = (rho_np1 = after,)
    fn = () -> H._implicit_em_constraint_defects(w, f, before, one(T), true)
    fn()
    bytes = @allocated fn()
    @show T n bytes
end
function check_product(T)
    # Exact GMP integers over non-unit dyadic volumes. Compare against an independent
    # MPFR division with precision above every numerator and denominator width used.
    rng = Xoshiro(0x147)
    setprecision(BigFloat, 8192) do
        for j = 1:1536
            dx = ntuple(i -> ldexp(T(0.5) + rand(rng, T), rand(rng, -60:60)), 3)
            volume = prod(Q, dx)
            factor = H._PreparedFactor(inv(volume))
            nbits =
                rand(rng, (1, 2, 24, 53, 61, 93, 116, 119, 120, 121, 127, 128, 212, 384, 650, 1330))
            word = rand(rng, BigInt(1):((big(1)<<nbits)-1))
            isodd(j) && (word = -word)
            power = rand(
                rng,
                (
                    -2300,
                    -152,
                    -149,
                    -1074,
                    -1060,
                    -21,
                    0,
                    30,
                    99,
                    930,
                    1024,
                    rand(rng, -2300:1100),
                    -nbits,
                ),
            )
            v = BigFloat(word) * BigFloat(2)^power / BigFloat(volume)
            expected = T(v)
            for nearest in (true, false)
                @test isequal(H._round_product(T, word, factor, power, nearest, BigInt()), expected)
            end
        end
    end
end
@testset "Independent arithmetic in $T" for T in (Float32, Float64)
    check_continuity(T)
    check_product(T)
end
