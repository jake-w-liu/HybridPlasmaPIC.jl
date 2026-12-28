function sweep(T)
    q = nextfloat(zero(T))
    hits = misses = extra = bad = total = 0
    p = ParticleSet{1,T}(1; q = -1, m = 1)
    work = ntuple(_ -> zeros(T, 1), 3)
    for seed = 1:12
        r = Xoshiro(seed)
        ntuple(_ -> randn(r, T), 3)
        rand(r, T)
        c = 2big(rand(r, T)) - 1
        t = big(rand(r, T))
        s = sqrt(1 - c^2)
        sy, cx = sincospi(2t)
        dir = (s * cx, s * sy, c)
        for j = 1:3, power in (0, 1, 4, 12), parity in (2, 3), sign in (-1, 1)
            drift = sign * nextfloat(ldexp(floatmin(T), power), parity)
            v = ntuple(_ -> drift, 3)
            unit = ldexp(q, power)
            a = mod1(j + 1, 3)
            u = ntuple(i -> i == a ? drift + 32unit : drift, 3)
            ratio = 64abs(dir[j])
            ratio > 1 || continue
            mass = T(inv(ratio - 1))
            for m in (prevfloat(mass), mass, nextfloat(mass))
                total += 1
                physical = ntuple(
                    i ->
                        BigFloat(v[i]) + 32big(unit) * big(m) / (1 + big(m)) * (dir[i] + (i == a)),
                    3,
                )
                expected = map(T, physical)
                foreach(arr -> arr[1] = drift, p.v)
                gas = Xoshiro(seed)
                collide_neutral_mcc!(
                    p,
                    T(64) / eps(T);
                    nσ = inv(floatmin(T)),
                    m_n = m,
                    T_n = 0,
                    u_n = u,
                    rng = gas,
                    work,
                )
                @assert gas == r
                got = map(first, p.v)
                hits += expected[j] != drift
                misses += expected[j] != drift && got[j] == drift
                extra += expected[j] == drift && got[j] != drift
                bad += got != expected
                got != expected &&
                    bad < 3 &&
                    println((; T, seed, power, j, m, drift, expected, got))
            end
        end
    end
    println((; T, total, hits, misses, extra, bad))
    AFTER && @test bad == misses == extra == 0
end
@testset "translated tiny impulses" begin
    for T in (Float32, Float64)
        sweep(T)
    end
end
