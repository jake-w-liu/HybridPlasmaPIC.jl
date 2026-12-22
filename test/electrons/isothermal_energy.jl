# The free energy Te*∫ n*log(n) dV of isothermal electrons.
using HybridPlasmaPIC, Test, Main.TestSupport
include("support/rounding.jl")

const TYPES = [(T, C) for T in (Float32, Float64), C in (Float32, Float64)]

# The parts of n*log(n) = d + d^2/2 - ... of a density 1 + d nearly cancel in the sum.
@testset "A nearly uniform density gives the rounded energy, $T and $C" for (T, C) in TYPES
    e = eps(T)
    wave = [1 + round(1024sinpi(T(i) / 4)) / 2^20 for i = 1:8]
    for n in (
            T[1+e, 1-e],
            T[1+e, 1-e/2, 1-e/2],
            T[1+2.0^-8, 1-2.0^-8, 1, 0, -1],
            T[1-2.0^-8],
            T[1+2.0^-12, 1-2.0^-13, 1-2.0^-13],
            T.(wave),
            T[1, 1],
        ),
        Te in (C(0.7), C(1), C(0))

        value, exact = energies(n, IsothermalElectrons(Te), T(0.5), T(1.5), T(3))
        @test value === T(exact)
    end
    # The product of the temperature and the first cell sizes is too large.
    huge = floatmax(T) / 8
    value, exact = energies(T[1+2.0^-10], IsothermalElectrons(C(1)), huge, huge, 1 / huge)
    @test value === T(exact)
end

@testset "Any density gives two wrong last digits at most, $T and $C" for (T, C) in TYPES
    for n in (T[0.3, 2.5, -1, 0, 4], T[3, 3, 0.5, 0.5], T[1e-5], T[3e4, 1, 7e-3])
        value, exact = energies(n, IsothermalElectrons(C(0.7)), T(0.5), T(1.5))
        @test ulps(value, exact) <= 2
    end
end

@testset "Terms that cancel or leave the range give the rounded energy, $T" for (T, s) in (
    (Float32, 2.0f0^90),
    (Float64, 2.0^700),
)
    # The logarithms of powers of two cancel exactly.
    for n in (T[2, 0.5, 0.5, 0.5, 0.5], T[4; fill(0.5, 16)])
        @test first(energies(n, IsothermalElectrons(T(0.7)), T(0.5))) === T(0)
    end
    for (n, Te, dx) in (
        (T[1.5, 0.75], T(1), (s, s, 1 / s)),
        (T[1.5, 0.75], T(1), (1 / s, 1 / s, s)),
        (T[2], floatmax(T), (T(0.25),)),
        (T[2], floatmax(T), (T(8),)),
        (T[0.5], nextfloat(T(0)), (s,)),
        (T[0.5], nextfloat(T(0)), (T(1),)),
        (T[s, 3s], T(3) / s, (T(1),)),
        (T[s, 3s], T(3), (s,)),
        (T[1/s, 3/s], T(3), (1 / s,)),
    )
        value, exact = energies(n, IsothermalElectrons(Te), dx...)
        @test value === T(exact)
    end
end

@testset "An infinite density gives no finite energy" begin
    for (bad, energy) in ((Inf, Inf), (NaN, NaN), (-Inf, 1.5log(1.5)))
        n = [1.5, bad]
        @test isequal(first(energies(n, IsothermalElectrons(1.0), 1.0)), energy)
    end
end
