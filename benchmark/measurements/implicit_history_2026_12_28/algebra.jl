using HybridPlasmaPIC, Test, Random
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
function sample(rng, T)
    kind = rand(rng, 1:16)
    kind == 1 && return zero(T)
    kind == 2 && return nextfloat(zero(T))
    kind == 3 && return -floatmax(T)
    kind == 4 && return floatmax(T)
    kind == 5 && return -floatmin(T)
    power = rand(rng, exponent(floatmin(T)):exponent(floatmax(T)))
    return ldexp(T(2) * rand(rng, T) - one(T), power)
end
function check(T, seed)
    r = Xoshiro(seed)
    v() = ntuple(_ -> [sample(r, T) for i = 1:3], 3)
    E0, E, B0, B, J, Jraw = v(), v(), v(), v(), v(), v()
    st = (; c = T(1 / 2), g = (; dx = (T(1 / 4),), n = (3,)))
    scales = (
        one(T),
        max(one(T), maximum(maximum(abs, a) for a in E0)),
        max(one(T), maximum(maximum(abs, a) for a in B0)),
    )
    function ref(a, b)
        return sum(Q(a[d][i]) * Q(b[d][i]) for i = 1:3, d = 1:3) / 4
    end
    mid = ntuple(d -> [T((Q(a) + Q(b)) / 2) for (a, b) in zip(E0[d], E[d])], 3)
    first = (ref(E0, E0) + ref(B0, B0) / 4) / 2
    last = (ref(E, E) + ref(B, B) / 4) / 2
    dt = T(1 / 16)
    report = (;
        scales,
        dt,
        delta_field = last - first,
        raw_work = Q(dt) * ref(mid, Jraw),
        current_work = Q(dt) * ref(mid, J),
    )
    vals = H._implicit_em_field_moments(st, (; E, B, J, Jraw))
    @test vals == (last, ref(E, J), ref(J, J), ref(E, Jraw), ref(Jraw, Jraw))
    @test H._implicit_em_check_field_history(st, report, vals) == last
    for d = 1:3, i = 1:3
        z = H._implicit_em_mean(E0[d][i], E[d][i])
        @test z == mid[d][i]
        @test abs(2Q(z) - Q(E0[d][i]) - Q(E[d][i])) <=
              Q(eps(T)) * max(1, abs(Q(E0[d][i])), abs(Q(E[d][i])))
    end
end
@testset "Independent signed grid work and rounding envelope" begin
    for T in (Float32, Float64), seed = 9001:9064
        check(T, seed)
    end
end
