include("startup.jl")
using Random, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
function oblique(T, seed, target)
    rng = Xoshiro(seed)
    ntuple(_ -> randn(rng, T), 3)
    rand(rng, T)
    c = 2BigFloat(rand(rng, T)) - 1
    y, x = sincospi(2BigFloat(rand(rng, T)))
    s = sqrt(1 - c^2)
    unit = (s * x, s * y, c)
    # A common transverse drift hides a small component. The same initial and
    # final states of the other two components are exactly representable.
    v = ntuple(j -> T(j == target ? 0 : 4), 3)
    u = map((z, d) -> T(z - d), v, unit)
    g = map(-, map(BigFloat, v), map(BigFloat, u))
    speed = sqrt(sum(abs2, g))
    expected = ntuple(j -> T((BigFloat(v[j]) + u[j] + speed * unit[j]) / 2), 3)
    (; v, u, expected, seed, rng)
end
function direct(T; limit = 512)
    bad = erased = wrong_other = 0
    agree = Dict()
    for d = 1:3, seed = 1:limit
        (; v, u, expected, rng) = oblique(T, seed, d)
        gas = Xoshiro(seed)
        p = ParticleSet{1,T}(1; q = -1, m = 1)
        foreach((buf, x) -> buf[1] = x, p.v, v)
        collide_neutral_mcc!(p, one(T); nσ = 64, T_n = 0, m_n = 1, u_n = u, rng = gas)
        @assert gas == rng
        out = map(first, p.v)
        lost = out[d] != expected[d]
        bad += lost
        erased += iszero(out[d]) && !iszero(expected[d])
        wrong_other += any(j -> j != d && out[j] != expected[j], 1:3)
        r0 = sum(abs2, map(-, map(Q, expected), map(Q, v)))
        r1 = sum(abs2, map(-, map(Q, out), map(Q, v)))
        threshold = Q(eps(T))^2 / 128
        if (r0 > 2threshold) != (r1 > 2threshold) && !haskey(agree, (d, r0 > 2threshold))
            agree[(d, r0 > 2threshold)] = seed
            @show T d seed v u expected out
        end
    end
    @show T limit bad erased wrong_other agree
    get(ENV, "AUDIT_EXPECT_FIXED", "") == "1" && @test bad == 0 && erased == 0 && wrong_other == 0
end
function coupled(T, d, seed)
    (; v, u, rng, expected) = oblique(T, seed, d)
    binding = eps(T)^2 / 128
    g = FourierGrid((2,), (one(T),))
    ps = map(enumerate((-one(T), one(T)))) do (j, q)
        p = ParticleSet{1,T}(1; q, m = (j == 1 ? one(T) : T(4)))
        p.x[1][1] = T(1 / 4)
        p.weight[1] = one(T)
        p.id[1] = j
        foreach((buf, x) -> buf[1] = x, p.v, v)
        p
    end
    gas = (; nσ = 64, mass = 1, velocity = u, rng = Xoshiro(seed))
    st = IonizingElectrostaticPIC(
        g,
        ps;
        neutral_inventory = 1,
        cross_section = 65536 / eps(T),
        E_iz = binding,
        neutral_velocity = v,
        elastic_neutral = gas,
        rng = Xoshiro(323175),
    )
    init!(st, ps)
    step!(st, ps, one(T))
    hit = sum(abs2, map(-, map(Q, expected), map(Q, v))) > 2Q(binding)
    x = map(-, map(Q, v), st.elastic.last.bath_momentum)
    measured = map(T, x)
    actual = st.last.events
    @show T d seed v u expected measured hit actual st.nextid
    @test st.elastic.rng == rng
    H._validate_checkpoint_state(H._checkpoint_state(st, ps), st)
    if get(ENV, "AUDIT_EXPECT_FIXED", "") == "1"
        @test hit == actual
        @test expected == measured
        @test st.nextid == 3 + 2hit
    end
end
for T in (Float32, Float64)
    direct(T)
    for d = 1:3, seed = 1:3
        coupled(T, d, seed)
    end
end
@show Sys.maxrss()
