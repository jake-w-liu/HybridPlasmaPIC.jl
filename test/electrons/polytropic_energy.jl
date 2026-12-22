# The energy ∫ p/(γ - 1) dV of polytropic electrons, or (pe0/n0)*∫ n*log(n) dV for γ = 1.
using HybridPlasmaPIC, Test, Main.TestSupport
include("support/rounding.jl")

const TYPES = [(T, C) for T in (Float32, Float64), C in (Float32, Float64)]

@testset "The energy has a few wrong last digits at most, $T and $C" for (T, C) in TYPES
    for γ in (C(0.1), prevfloat(C(1)), C(1), nextfloat(C(1)), C(5 / 3), C(3.7)),
        n in (T[0.3, 0.75, 0.75, 2.9, 0, -1], T[1.3])

        c = PolytropicElectrons(C(0.7), C(1.3), γ)
        @test ulps(energies(n, c, T(0.5), T(1.5), T(3))...) <= 4
    end
    # The logarithms of these densities nearly cancel for γ = 1, and the reference divides.
    e = eps(T)
    for n in (T[1+e, 1-e/2, 1-e/2], T[1+2.0^-8, 1-2.0^-8]), n0 in (C(0.7), C(1.3))
        value, exact = energies(n, PolytropicElectrons(C(0.7), n0, C(1)), T(0.5))
        @test value === T(exact)
    end
end

@testset "Factors of any size give the rounded energy, $T" for (T, s) in (
    (Float32, 2.0f0^60),
    (Float64, 2.0^600),
)
    for (n, (pe0, n0, γ), dx) in (
        (T[3s, s], (0.7, 1, 3), (1 / s, 1 / s, T(1))),
        (T[3/s, 1/s], (0.7, 1, 3), (s, s, T(1))),
        (T[3s, 5s], (0.7, 1 / s, 0.5), (1 / s,)),
        (T[3s, 5s], (0.7, 1, 3), (s,)),
        (T[3/s, 5/s], (0.7, 1, 3), (1 / s,)),
        (T[3, 3], (0.7, 3, 2.5), (s, s, 1 / s)),
        (T[3, 0], (0.7, 0.9, 1 / eps(T)), (T(1),)),
        (T[3s, s], (0.7 / s, 1 / s, 1), (T(1),)),
        (T[2, 0.5, 0.5, 0.5, 0.5], (0.7, 1.3, 1), (T(1),)),
        (T[3, 5], (0, 1, 3), (T(1),)),
        (T[-1, 0], (0.7, 1, 3), (T(1),)),
    )
        value, exact = energies(n, PolytropicElectrons(T(pe0), T(n0), T(γ)), dx...)
        @test value == T(exact)
    end
end

@testset "An energy halfway between two numbers gets an even last digit" begin
    # The product a*b = 1 + 2^-26 + 2^-27 + 2^-53 needs one digit more than a number has.
    a, b, s = 1 + 2.0^-26, 1 + 2.0^-27, 2.0^600
    even = 1 + 3 * 2.0^-27
    # The two powers add up to one: 9/25 + 16/25 for γ = 2 and 3/5 + 2/5 for γ = 1/2.
    pair, _ = energies(s .* [3, 4], PolytropicElectrons(a / 2.0^700, 5.0, 2.0), b / 2.0^500)
    @test pair == even
    pair, _ = energies(s .* [9, 4], PolytropicElectrons(a / 2s, 25 / s, 0.5), b)
    @test pair == -even
    # The product 49*c is odd and needs 54 digits, and the ratio 7/3 is no binary number.
    c = 183820392953899
    @test first(energies([7s], PolytropicElectrons(9c / s, 3.0, 2.0), 1 / s)) == 2.0^53 + 60
    # A second density adds less than any number, but this decides the direction.
    for k in (26, 27)
        closure = PolytropicElectrons(a, 1.0, 2.0^2k)
        @test first(energies([1, 0.5], closure, 2.0^k - 1, 2.0^k + 1, b)) == nextfloat(even)
    end
end
