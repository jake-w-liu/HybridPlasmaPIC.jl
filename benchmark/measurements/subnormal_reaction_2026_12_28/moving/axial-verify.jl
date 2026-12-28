include("startup.jl")
using Random, Test
const Q = Rational{BigInt}
function event(T, seed, V, uz = one(T))
    rng = Xoshiro(seed)
    ntuple(_ -> randn(rng, T), 3)
    d = rand(rng, T)
    angle = T(2) * rand(rng, T) - one(T)
    turn = rand(rng, T)
    angle < -T(0.125) || return nothing
    # Elastic restricted to incident relative velocity parallel to +z; m_p=-cos(chi), m_n=1.
    # Post-collision v_z equals partner z velocity identically, for every V>uz.
    m = -angle
    ref = setprecision(BigFloat, 384) do
        si, co = sincospi(2BigFloat(turn))
        t = sqrt((1 - BigFloat(angle)^2)) * (BigFloat(V) - uz) / (1 + BigFloat(m))
        return (T(co * t), T(si * t), T(uz))
    end
    return (; V, uz, rng, ref, seed, m, turn)
end
function scan(T; limit = 4096)
    examples = []
    eligible = badz = both = samexy = allbad = 0
    for seed = 1:limit
        V = ldexp(one(T), precision(T) + 5)
        a = event(T, seed, V)
        a === nothing && continue
        (; uz, rng, ref, m, turn) = a
        eligible += 1
        ps = ParticleSet{1,T}(1; q = -1, m)
        ps.v[3][1] = V
        rr = Xoshiro(seed)
        collide_neutral_mcc!(
            ps,
            one(T);
            nσ = one(T),
            T_n = zero(T),
            m_n = one(T),
            u_n = (zero(T), zero(T), uz),
            rng = rr,
        )
        out = map(first, ps.v)
        @assert rr == rng
        equalxy = out[1:2] == ref[1:2]
        samexy += equalxy
        if out[3] != uz
            badz += 1
            both += equalxy
            if equalxy && length(examples) < 3
                push!(examples, a)
                @show T seed V m turn ref out
            end
        end
        allbad += ref != out
    end
    @show T limit eligible badz both samexy allbad
    @test badz == 0 && allbad == 0
    return examples
end
function coupled(T, a)
    (; V, uz, rng, ref, seed, m) = a
    for z in (zero(T), uz)
        g = FourierGrid((2,), (one(T),))
        ps = map(enumerate((-one(T), one(T)))) do (j, q)
            p = ParticleSet{1,T}(1; q, m = (j == 1 ? m : T(4)))
            p.v[3][1] = j == 1 ? V : 0
            p.x[1][1] = T(0.25)
            p.weight[1] = 1
            p.id[1] = j
            p
        end
        gas = (; nσ = 1, mass = 1, velocity = (zero(T), zero(T), uz), rng = Xoshiro(seed))
        target = (ref[1], ref[2], z)
        expected = Q(m) * sum(abs2, map(-, map(Q, ref), map(Q, target))) / 2 > Q(m / 4)
        st = IonizingElectrostaticPIC(
            g,
            ps;
            neutral_inventory = one(T),
            cross_section = T(128),
            E_iz = m / 4,
            neutral_velocity = target,
            elastic_neutral = gas,
            rng = Xoshiro(991),
        )
        init!(st, ps)
        step!(st, ps, one(T))
        @assert st.elastic.rng == rng
        pre_z = Q(V) - st.elastic.last.bath_momentum[3] / Q(m)
        @show T seed z pre_z expected st.last.events st.nextid
        HybridPlasmaPIC._validate_checkpoint_state(HybridPlasmaPIC._checkpoint_state(st, ps), st)
        @test st.last.events == expected && pre_z == 1 && st.nextid == 3 + 2expected
        flush(stdout)
    end
end
for T in (Float32, Float64)
    examples = scan(T)
    for seed in (T === Float32 ? (25, 52, 54) : (4, 70, 78))
        coupled(T, event(T, seed, ldexp(one(T), precision(T) + 5)))
    end
end
@show Sys.maxrss()
