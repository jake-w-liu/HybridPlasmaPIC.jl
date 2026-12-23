# Numbers of double-double precision for trial values.
using HybridPlasmaPIC, Random, Test
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const Q = Rational{BigInt}
const Double = H._DoubleDouble
exactly(x) = H._exact_rational(x)

@testset "Each operation keeps about 103 bits" begin
    rng, unit = Xoshiro(139), 1 // big(2)^103
    draw() = Q(2rand(rng) - 1) * (1 + Q(rand(rng)) / big(2)^53) * Q(2)^rand(rng, -20:20)
    for _ = 1:200
        A, B = draw(), draw()
        a, b = Double(A), Double(B)
        @test abs(exactly(a) - A) <= abs(A) * unit
        A, B = exactly(a), exactly(b)
        @test abs(exactly(a + b) - (A + B)) <= abs(A + B) * unit
        @test abs(exactly(a - b) - (A - B)) <= abs(A - B) * unit
        @test abs(exactly(a * b) - A * B) <= abs(A * B) * unit
        @test abs(exactly(a / b) - A / B) <= abs(A / B) * 4unit
        @test abs(exactly(sqrt(abs(a)))^2 - abs(A)) <= abs(A) * 4unit
        @test (exactly(-a), exactly(abs(a))) == (-A, abs(A))
        @test (a < b, a <= b, isless(a, b), a == b) == (A < B, A <= B, A < B, false)
        @test H._from_exact(Float64, a) === H._from_exact(Float64, A)
    end
end

@testset "Integers and fractions convert as accurately as possible" begin
    for x in (true, 7, typemax(Int), typemin(Int), 2^53 + 1, big(2)^90 + 1, 0.1f0, 0.1)
        @test exactly(Double(x)) == Q(x)
        @test Double(1.0) * x == Double(x)
    end
    @test abs(exactly(Double(1 // 3)) - 1 // 3) <= 1 // big(2)^107
    @test H._number_maker(Double)(1 // 4) == Double(0.25)
    @test exactly(Double((1.0, 0x1p-80))) == 1 + 1 // big(2)^80
    @test exactly(Double(3.0)^2) == 9
    @test exactly(Double(3.0)^4) == 81
    @test !isfinite(Double(big(10) // 1 * big(10)^400))
end

@testset "Rounding down and up uses both parts" begin
    small = Double(2.0^-40)
    for whole in (-3, 0, 5, 2^60 + 1), (shift, below, above) in ((-small, -1, 0), (small, 0, 1))
        x = whole + shift
        @test (floor(Int, x), ceil(Int, x)) == (whole + below, whole + above)
        @test (H._floor_integer(x), H._ceil_integer(x)) == (whole + below, whole + above)
        @test floor(Int, Double(whole)) == ceil(Int, Double(whole)) == whole
    end
    @test_throws InexactError floor(Int, Double(1e30))
    @test_throws InexactError ceil(Int, Double(NaN))
    period = Double(0.75)
    @test exactly(mod(Double(2.0), period)) == 1 // 2
    @test exactly(mod(Double(-0.25), period)) == 1 // 2
    @test exactly(mod(Double(1.5), period)) == 0
    @test exactly(mod(Double(-1e-300), period)) == 3 // 4 - Q(1e-300)
end
