# Pairs of numbers that enclose an exact one.
using HybridPlasmaPIC, Random, Test
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const Q = Rational{BigInt}
holds(a, x) = a.lower <= x <= a.upper
width(a) = a.upper - a.lower

@testset "The exact result lies between the ends" begin
    rng = Xoshiro(7)
    for T in (Float32, Float64), _ = 1:60
        draw(k) = T(k == 4 ? 0 : ldexp(2rand(rng) - 1, rand(rng, -20:20)))
        stack = [(H._enclose(x), Q(x)) for x in map(draw, 1:4)]
        push!(stack, (H._enclose(Q(1, 3)), Q(1, 3)))
        for _ = 1:6
            (a, A), (b, B) = rand(rng, stack), rand(rng, stack)
            operation = rand(rng, (+, -, *))
            result, value = operation(a, b), operation(A, B)
            @test holds(result, value)
            square = H._enclosed_square(result)
            @test holds(square, value^2) && square.lower >= 0
            root = H._enclosed_root(square)
            @test Q(root.lower)^2 <= value^2 <= Q(root.upper)^2
            push!(stack, (result, value))
        end
    end
    # The ends of a single operation are neighbours of the rounded result.
    @test width(H._enclose(0.1) + H._enclose(0.2)) == 2eps(0.3)
    @test H._surely_zero(H._enclose(Q(0))) && !H._surely_zero(H._enclose(5.0e-324))
    @test holds(H._enclose(big"0.1"), Q(big"0.1"))
    # Too large numbers have an infinite end or none that can be compared.
    vast = H._enclose(floatmax()) * H._enclose(2.0)
    @test (vast.lower, vast.upper) == (floatmax(), Inf)
    lost = (vast - vast) * H._enclose(0.0)
    @test isnan(lost.lower) && isnan(H._enclosed_root(lost).upper)
end
