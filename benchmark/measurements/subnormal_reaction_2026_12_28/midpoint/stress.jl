using HybridPlasmaPIC, Random, Test
function stress(T; maxseed = 16)
    tiny = nextfloat(zero(T))
    h = T(64) / eps(T)
    rate = inv(floatmin(T))
    p = ParticleSet{1,T}(1; q = -1, m = 1)
    work = ntuple(_ -> zeros(T, 1), 3)
    yes = no = total = miss = spurious = errors = 0
    for seed = 1:maxseed
        rng = Xoshiro(seed)
        ntuple(_ -> randn(rng, T), 3)
        rand(rng, T)
        cosθ = 2big(rand(rng, T)) - 1
        turn = big(rand(rng, T))
        sy, cx = sincospi(2turn)
        direction = (sqrt(1 - cosθ^2) * cx, sqrt(1 - cosθ^2) * sy, cosθ)
        for s in (-1, 1), axis = 1:3, units in (2, 5, 8)
            dir = ntuple(c -> (c == axis ? s : 0) + direction[c], 3)
            threshold = units * maximum(abs, dir)
            threshold > 0.5 || continue
            u = ntuple(c -> (c == axis ? s * units * tiny : zero(T)), 3)
            mn = T(1 / (2threshold - 1))
            for m in (prevfloat(mn), mn, nextfloat(mn))
                total += 1
                expected = map(x -> T(units * big(m) * x / (1 + big(m)) * big(tiny)), dir)
                foreach(v -> fill!(v, zero(T)), p.v)
                seen = Xoshiro(seed)
                collide_neutral_mcc!(p, h; nσ = rate, m_n = m, u_n = u, T_n = 0, rng = seen, work)
                @assert seen == rng
                observed = map(only, p.v)
                yes += any(!iszero, expected)
                no += all(iszero, expected)
                miss += any(!iszero, expected) && all(iszero, observed)
                spurious += all(iszero, expected) && any(!iszero, observed)
                errors += observed != expected
                errors <= 2 &&
                    observed != expected &&
                    println((; T, s, seed, axis, units, m, expected, observed))
            end
        end
    end
    println((; T, total, yes, no, miss, spurious, errors))
    @test miss == spurious == errors == 0
end
@testset "All axes at half a subnormal unit" begin
    stress(Float32)
    stress(Float64)
end
