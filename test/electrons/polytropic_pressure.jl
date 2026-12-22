# The pressure pe0*(n/n0)^γ of polytropic electrons.
using HybridPlasmaPIC, Test, Main.TestSupport
include("support/rounding.jl")

pressure(S, n, c) = electron_pressure!(similar(n, S), n, c)
expected(n, c) = exactly(() -> big(c.pe0) .* (max.(big.(n), 0) ./ big(c.n0)) .^ big(c.γ))

@testset "The pressure has a few wrong last digits at most" begin
    for S in (Float32, Float64), T in (Float32, Float64), C in (Float32, Float64)
        n = T[0.3, 0.75, 0.75, 1, 1.4, 2.9, 0, -1]
        for γ in (C(0.1), C(1), nextfloat(C(1)), C(5 / 3), C(3.7), C(17))
            c = PolytropicElectrons(C(0.7), C(1.3), γ)
            @test all(<=(4), ulps.(pressure(S, n, c), expected(n, c)))
        end
    end
end

@testset "Factors of any size give the rounded pressure, $T" for (T, s, γ) in (
    (Float32, 2.0f0^100, 1.43f0),
    (Float64, 2.0^600, 1.77),
)
    for (n, pe0, n0, γ) in (
        # The power, its inverse and the ratio leave the range of the numbers in turn.
        (3s, 0.7 / s, 1, 2),
        (3 / s, 0.7s, 1, 2),
        (3s, 0.7, 1 / s, 0.5),
        # The exponent enlarges the rounding error of the ratio.
        (2, 0.7, prevfloat(T(2)), 1 / eps(T)),
        # The pressure is subnormal, too small or too large.
        (3 / s, 1, 1, γ),
        (1 / 2, 1, 1, floatmax(T)),
        (2, 1, 1, floatmax(T)),
        (3s, 1, 1, 3),
    )
        c = PolytropicElectrons(T(pe0), T(n0), T(γ))
        @test only(pressure(T, T[n], c)) === T(only(expected(T[n], c)))
    end
end

@testset "A pressure halfway between two numbers gets an even last digit" begin
    # The products 9*m and 3*m are odd and need 54 digits, one more than a number has.
    m, s = 1000799917193445, 2.0^600
    square = PolytropicElectrons(m / 2.0^900, 1.0, 2.0)
    @test only(pressure(Float64, [3s], square)) == 2.0^353 * (1 + 3 * 2.0^-51)
    m = 3002399751580331
    root = PolytropicElectrons(m / 2.0^652, 1 / s, 0.5)
    @test only(pressure(Float64, [9s], root)) == 2.0
end

@testset "Every storage of the density gives the same pressure" begin
    c = PolytropicElectrons(0.7, 1.3, 5 / 3)
    n = [0.3 0.3 1.4; 2.9 -1 0.75]
    p = pressure(Float64, n, c)
    @test electron_pressure!(zeros(2, 3), view(n, :, :), c) == p
    @test electron_pressure!(zeros(3, 2), permutedims(n), c) == p'
    @test electron_pressure!(zeros(2, 3), PermutedDimsArray(permutedims(n), (2, 1)), c) == p
    shared = [0.0; vec(n)]
    electron_pressure!(view(shared, 1:6), view(shared, 2:7), c)
    @test shared[1:6] == vec(p)
    @test electron_pressure!(n, n, c) === n == p
    # Other numbers use the formula directly.
    mixed = Union{Float32,Float64}[0.75f0, 1.5, -1]
    @test electron_pressure!(zeros(3), mixed, c) ≈ expected([0.75, 1.5, -1], c) rtol = 8eps()
    precise = PolytropicElectrons(big(0.7), big(1.3), big(2.0))
    @test electron_pressure!(big.(zeros(1)), [big(2.6)], precise) ≈ [2.8] rtol = 8eps()
    # Infinite densities follow the formula, too.
    @test isequal(pressure(Float64, [Inf, -Inf, NaN], c), [Inf, 0, NaN])
    @test pressure(Float64, [1.0, 2.0], PolytropicElectrons(0, 1, 2)) == [0, 0]
end
