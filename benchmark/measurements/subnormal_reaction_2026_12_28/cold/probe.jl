using Test, HybridPlasmaPIC, Random, FFTW, LinearAlgebra, Serialization
FFTW.set_num_threads(1)
include(joinpath(pwd(), "test/integrators/support/ionizing.jl"))
module Fixtures
using Test
using HybridPlasmaPIC
include(joinpath(pwd(), "test/particles/support/collisions.jl"))
end
println((pathof(H), VERSION, Threads.nthreads(), BLAS.get_num_threads()))
function pole(T)
    M = ldexp(one(T), precision(T) + 4)
    for (v, u, kind) in ((one(T), M, :forward), (M, one(T), :reverse)), axis in (1, 2, 3)
        if axis != 3
            v, u = -v, -u
        end
        velocity = ntuple(j -> j == axis ? u : zero(T), 3)
        g = FourierGrid((2,), (one(T),))
        ps = together(g, [(T(1 / 4),)]; speed = 0)
        p = ps[1]
        p.v[axis][1] = v
        zdraw = axis == 3 ? 0.0 : 0.5
        rng = Fixtures.Draws(
            fill(:normal => 0, 3)...,
            :uniform => 0.5,
            :uniform => zdraw,
            :uniform => (axis == 2 ? 0.25 : 0.0),
        )
        collide_neutral_mcc!(p, 1; nσ = 1, T_n = 0, m_n = 1, u_n = velocity, rng)
        expected = kind == :forward ? v : u
        actual = p.v[axis][1]
        println((:direct, T, kind, axis, expected, actual, map(first, p.v)))
        last(ARGS) == "strict" && @assert actual == expected
    end
end
function compound()
    T = Float32
    M = ldexp(one(T), precision(T) + 4)
    for (v, u, kind) in ((one(T), M, :forward), (M, one(T), :reverse))
        velocity = (zero(T), zero(T), u)
        rng = Xoshiro(4, 4, 4, 0)
        s = copy(rng)
        draws = (ntuple(i -> randn(s, T), 3), ntuple(i -> rand(s, T), 3))
        println((:draws, T, draws))
        @assert iszero(draws[2][2])
        g = FourierGrid((2,), (one(T),))
        ps = together(g, [(T(1 / 4),)]; speed = 0)
        ps[1].v[3][1] = v
        gas = (; nσ = 1, mass = 1, velocity, rng)
        st, _ = started(
            g,
            ps;
            neutral_inventory = 1,
            cross_section = CERTAIN,
            E_iz = T(3 / 8),
            elastic_neutral = gas,
        )
        step!(st, ps, 1)
        println((
            :compound,
            T,
            kind,
            st.last.events,
            ps[1].v[3],
            st.elastic.last,
            st.elastic.rng == s,
        ))
        if last(ARGS) == "strict"
            @assert st.last.events == 1 && st.elastic.rng == s
            @assert ps[1].v[3][1] == T(1 / 2)
            H._validate_checkpoint_state(H._checkpoint_state(st, ps), st)
        end
    end
end
function beam(T)
    g = FourierGrid((2,), (one(T),))
    for n in (1, 8), bath in (:fixed, :recoiling)
        ps = together(g, spread(n); speed = 0)
        cfg =
            bath == :fixed ? (; nσ = 1) :
            (; inventory = 128, cross_section = 1 / 128, thermal_energy = 0)
        gas = (; cfg..., mass = 2, velocity = (0, 0, 0), rng = Xoshiro(42))
        st, _ = started(
            g,
            ps;
            neutral_inventory = 0,
            cross_section = 0,
            E_iz = 0,
            elastic_neutral = gas,
        )
        step!(st, ps, T(1 / 8))
        record = H._checkpoint_state(st, ps)
        transfer = (bath_energy = Q(n) / 2, bath_momentum = (Q(0), Q(n), Q(0)))
        bad = merge(record, (last_elastic = transfer, total_elastic = transfer))
        # |g|=1. All incident speeds equal 1 in y. CM drift 1/3 and radius 2/3,
        # so final speed >=1/3. The corrupt all-zero final speed is impossible.
        try
            H._restore_checkpoint_state!(st, ps, bad)
            println((:impossible_beam, T, n, bath, "ACCEPTED", st.elastic.last, ps[1].v[2]))
            last(ARGS) == "strict" && error("accepted impossible beam")
        catch e
            e isa ArgumentError || rethrow()
            println((:impossible_beam, T, n, bath, e))
        end
    end
end
for T in (Float32, Float64)
    pole(T)
    beam(T)
end
compound()
