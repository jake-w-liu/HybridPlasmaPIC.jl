using HybridPlasmaPIC, Random, Test, FFTW, LinearAlgebra
FFTW.set_num_threads(1)
@show VERSION Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads() pathof(
    HybridPlasmaPIC,
)
@assert VERSION == v"1.13.5" &&
        Threads.nthreads() == BLAS.get_num_threads() == FFTW.get_num_threads() == 1
@assert startswith(pathof(HybridPlasmaPIC), pwd())
module Fixtures
using HybridPlasmaPIC, Test
include(joinpath(pwd(), "test/particles/support/collisions.jl"))
end
function simple(k; ordinary = false)
    T = Float64
    q = nextfloat(0.0)
    n = 32768
    h = 64 / eps(T)
    rate = inv(floatmin(T))
    C = 1 - 2.0^-k
    sn = sqrt(1 - C * C)
    sx = sqrt(1 - big(C)^2)
    alpha = 1 / (n * (sn + sx))
    mn = Float64(alpha / (1 - alpha))
    u = (0.0, 0.0, ordinary ? -1.0 : -n * q)
    rng = Fixtures.Draws(
        fill(:normal => 0, 3)...,
        :uniform => 0.25,
        :uniform => (1 + C) / 2,
        :uniform => 0,
    )
    p = ParticleSet{1,T}(1; q = -1, m = 1)
    collide_neutral_mcc!(p, h; nσ = rate, T_n = 0, m_n = mn, u_n = u, rng)
    observed = map(only, p.v)
    desired = big(mn) * abs(big(u[3])) / (1 + big(mn)) .* (sx, 0.0, big(C) - 1)
    expected = Float64.(desired)
    units = Float64.(desired ./ big(q))
    err = maximum(abs, observed .- desired) / eps(T) / maximum(abs, desired)
    println((; k, ordinary, mn, expected, observed, units, error_eps = Float64(err)))
    if "strict" in ARGS
        @test ordinary ? err < 64 : observed == expected
    end
end
function search()
    for j = 1:15,
        i = 0:63,
        a in (1, 3, 5, 7, 9, 11, 17, 19, 25, 31, 127, 255, 513, 1025),
        mask = 0:15

        words = ntuple(
            c ->
                (((j >> (c - 1)) & 1) != 0 ? UInt64(a) << i : UInt64(0)) ⊻
                UInt64((mask >> (c - 1)) & 1),
            4,
        )
        s = Xoshiro(words...)
        ntuple(_ -> randn(s, Float64), 3)
        rand(s, Float64)
        C = 2rand(s, Float64) - 1
        d = 1 - abs(C)
        if 2.0^-31 < d < 2.0^-23
            turn = rand(s, Float64)
            sn = sqrt(1 - C * C)
            sx = sqrt(1 - big(C)^2)
            abs(sn - sx) > 1.2e-13 || continue
            println((; words, C, d, turn, sn, sx = Float64(sx)))
            return words
        end
    end
end
function fromwords(words)
    s = Xoshiro(words...)
    ntuple(_ -> randn(s, Float64), 3)
    rand(s, Float64)
    C = 2rand(s, Float64) - 1
    turn = rand(s, Float64)
    sx = sqrt(1 - big(C)^2)
    n = 32768
    sy, cx = sincospi(2big(turn))
    alpha = 1 / (n * (sqrt(1 - C * C) + sx) * max(abs(sy), abs(cx)))
    mn = Float64(alpha / (1 - alpha))
    q = nextfloat(0.0)
    h = 64 / eps()
    rate = inv(floatmin())
    u = (0.0, 0.0, -sign(C) * n * q)
    desired = (big(mn) * n / (1 + big(mn))) .* (sx * cx, sx * sy, big(C) - sign(C))
    expected = Float64.(desired .* big(q))
    p = ParticleSet{1,Float64}(1; q = -1, m = 1)
    rng = Xoshiro(words...)
    collide_neutral_mcc!(p, h; nσ = rate, T_n = 0, m_n = mn, u_n = u, rng)
    observed = map(only, p.v)
    @assert s == rng
    println((; words, C, turn, mn, u, desired = Float64.(desired), expected, observed))
    ps = [ParticleSet{1,Float64}(1; q, m = q < 0 ? 1 : 4) for q in (-1, 1)]
    ps[2].id[1] = 2
    g = FourierGrid((2,), (1.0,))
    elastic_neutral = (; nσ = rate, velocity = u, mass = mn, rng = Xoshiro(words...))
    st = init!(
        IonizingElectrostaticPIC(
            g,
            ps;
            neutral_inventory = 1,
            cross_section = rate,
            E_iz = 0,
            rng = Xoshiro(888),
            elastic_neutral,
        ),
        ps,
    )
    step!(st, ps, h)
    H = HybridPlasmaPIC
    H._validate_checkpoint_state(H._checkpoint_state(st, ps), st)
    @show st.last.events st.nextid st.rng == Xoshiro(888)
    p2 = [ParticleSet{1,Float64}(1; q, m = q < 0 ? 1 : 4) for q in (-1, 1)]
    p2[2].id[1] = 2
    gas2 = (; nσ = 64.0, velocity = (0.0, 0.0, -sign(C)), mass = mn, rng = Xoshiro(words...))
    input = deepcopy(p2[1])
    collide_neutral_mcc!(
        input,
        1.0;
        nσ = 64.0,
        T_n = 0,
        m_n = mn,
        u_n = gas2.velocity,
        rng = Xoshiro(words...),
    )
    actual_ke = sum(x -> big(only(x))^2, input.v) / 2
    true_ke = (big(mn) / (1 + big(mn)))^2 * (1 - abs(big(C)))
    Eiz = 1.2332680465078064e-10
    normal = init!(
        IonizingElectrostaticPIC(
            g,
            p2;
            neutral_inventory = 1,
            cross_section = 2.0^23,
            E_iz = Eiz,
            rng = Xoshiro(888),
            elastic_neutral = gas2,
        ),
        p2,
    )
    step!(normal, p2, 1.0)
    @show Eiz Float64(true_ke) Float64(actual_ke) normal.last.events normal.nextid normal.rng ==
                                                                                   Xoshiro(888)
    H._validate_checkpoint_state(H._checkpoint_state(normal, p2), normal)
    if "strict" in ARGS
        @test abs(actual_ke / true_ke - 1) < 64eps()
        @test normal.last.events == Int(true_ke > Eiz)
        @test normal.elastic.rng == rng
        @test observed == expected
        @test st.last.events == Int(any(!iszero, expected))
        @test st.elastic.rng == rng
    end
end
@testset "Resolved direction at the poles" begin
    for ordinary in (false, true), k = 27:28
        simple(k; ordinary)
    end
    words = (24, 24, 24, 0)
    @assert !isnothing(words)
    fromwords(words)
end
