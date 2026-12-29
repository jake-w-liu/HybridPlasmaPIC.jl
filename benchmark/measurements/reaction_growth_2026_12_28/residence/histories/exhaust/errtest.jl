using HybridPlasmaPIC, Test, Random
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
function exact_error()
    rng = Xoshiro(61)
    pow2(k) = k > 0 ? Q(big(1) << k) : 1 // (big(1) << (-k))
    scale = big(1) << 127
    function onecase(i)
        m = Q(rand(rng, 1:127) // rand(rng, 1:31)) * pow2(rand(rng, -90:90))
        u = ntuple(3) do j
            Q(rand(rng, -37:37) // rand(rng, 1:31)) * pow2(rand(rng, -1100:1100))
        end
        common = mod(i, 3)
        u = ntuple(j -> j <= common ? Q(3 // 16) : u[j], 3)
        specific = sum(abs2, u) / 2
        invariant = common * Q(3 // 16)^2 / 2
        heat = mod(i, 7) == 0 ? Q(0) : pow2(rand(rng, -1200:1200))
        state = (
            mass = m,
            energy = m * specific + heat,
            momentum = map(p -> m * p, u),
            thermal_energy = heat,
        )
        x = Q(rand(rng, 1:31) // rand(rng, 1:29)) * pow2(rand(rng, -500:500))
        f = x / (1 + x)
        got = H._ionizing_es_maxwell_split(x, Q(0), Q(1), state)
        q = got.removed
        @test 0 <= scale * (f * m - q.mass) <= f * m
        @test scale * abs(f * state.energy - q.energy) <= 9 * f * state.energy
        @test scale * abs(f * (state.energy - m * invariant) - q.energy + q.mass * invariant) <=
              9 * f * (state.energy - m * invariant)
    end
    for i = 1:1200
        onecase(i)
    end
end
@testset "Exhaust energy bound on exact moments" begin
    exact_error()
end
