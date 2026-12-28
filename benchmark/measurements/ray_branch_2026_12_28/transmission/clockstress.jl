module ClockStress
using HybridPlasmaPIC, Random, Test, LinearAlgebra
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
function robust(T, seed)
    rng = Xoshiro(seed)
    nominal = 0
    for k = 1:100
        v = zero(T)
        exact = zero(Q)
        for s = 1:100
            e = if k < 20
                exponent(nextfloat(zero(T))) + rand(rng, 0:6)
            elseif k < 40
                -10
            else
                rand(rng, exponent(nextfloat(zero(T))):exponent(floatmax(T))-16)
            end
            h = max(eps(v), ldexp(1 + rand(rng, T), e))
            next = v + h
            @assert isfinite(next) && next > v && typeof(next) === T
            exact += Q(h)
            for opening in (v, nothing)
                H._tah_rf_elapsed_valid(exact, opening, next, s, h) ||
                    error((; T, exact, opening, next, s, h, k))
                nominal += 1
            end
            v = next
        end
    end
    return nominal
end
@testset "Accepted unequal, very small and very large RF timesteps" begin
    for T in (Float32, Float64)
        seed = 120
        count = robust(T, seed)
        println((; T, seed, count))
        @test count == 20000
    end
end
end
