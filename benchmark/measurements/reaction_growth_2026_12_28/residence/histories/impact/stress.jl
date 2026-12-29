using HybridPlasmaPIC, Random, Serialization, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
function physical(T, seed, pattern; count = 3)
    rng = Xoshiro(seed)
    drift = (T(0), T(0), T(0))
    f = rand(rng, T[1/2, 1/8, 7/8, 1/4, 3/8])
    me, mi = rand(rng, ((T(1), T(4)), (T(4), T(1)), (T(1 / 8), T(64)), (T(1), T(2))))
    m = me + mi
    factors = ((-one(T), me), (one(T), mi))
    stock = (mass = Q(0), energy = Q(0), momentum = ntuple(_ -> Q(0), 3))
    impact =
        H._ionizing_es_impact_setup(T, (neutral_mass = m, electron_fraction = f), drift, factors)
    st = (; factors, cross_section = one(T), impact_recoil = impact)
    e = H._ionizing_es_zero_impact()
    R = ntuple(_ -> Q(0), 3)
    L = W = M = born_energy = Q(0)
    born_momentum = R
    for k = 1:count
        wt = Q(rand(rng, T[1, 3/2, 1/8, 4]))
        exp =
            pattern === :subnormal ? exponent(nextfloat(zero(T))) + 10 :
            pattern === :huge ? exponent(floatmax(T)) - 12 : rand(rng, -20:20)
        value() = ldexp(T(rand(rng, -16:16)), exp)
        u = k == 1 && pattern === :rest ? drift : ntuple(_ -> value(), 3)
        v = ntuple(_ -> value(), 3)
        u == v && (v = Base.setindex(v, v[1] + ldexp(T(1), exp), 1))
        witness = (
            primary_id = UInt64(k),
            incoming = v,
            electron_direction = ntuple(_ -> randn(rng, T), 3),
            ion_direction = ntuple(_ -> randn(rng, T), 3),
        )
        frame = H._ionizing_es_impact_frame(impact.frame, map(Q, u))
        result, event = H._ionizing_es_impact_outcome(frame, witness, me, mi, zero(T))
        P, E, I = map(x -> map(Q, x), (result.primary, result.secondary, result.ion))
        rel = map(-, map(Q, v), map(Q, u))
        @test event.available == Q(me) * Q(m) / (Q(me) + Q(m)) * sum(abs2, rel) / 2
        @test event.kinetic_before ==
              (Q(me) * sum(abs2, map(Q, v)) + Q(m) * sum(abs2, map(Q, u))) / 2
        @test event.kinetic_after ==
              (Q(me) * (sum(abs2, P) + sum(abs2, E)) + Q(mi) * sum(abs2, I)) / 2
        @test event.momentum_after == ntuple(d -> Q(me) * (P[d] + E[d]) + Q(mi) * I[d], 3)
        e = H._ionizing_es_impact_combine(+, e, H._ionizing_es_impact_scale(event, wt))
        stock = (;
            mass = stock.mass + wt * Q(m),
            energy = stock.energy + wt * Q(m) * sum(abs2, map(Q, u)) / 2,
            momentum = ntuple(d -> stock.momentum[d] + wt * Q(m) * Q(u[d]), 3),
        )
        M += wt * Q(me)
        R = ntuple(d -> R[d] + wt * Q(me) * (Q(v[d]) - P[d]), 3)
        W += wt * Q(me) * sum((Q(v[d]) - P[d]) * Q(u[d]) for d = 1:3)
        L += wt * Q(me) * (sum(abs2, rel) - sum(abs2, map(-, P, map(Q, u)))) / 2
        born_energy += wt * (Q(me) * sum(abs2, E) + Q(mi) * sum(abs2, I)) / 2
        born_momentum = ntuple(d -> born_momentum[d] + wt * (Q(me) * E[d] + Q(mi) * I[d]), 3)
    end
    @test H._ionizing_es_check_impact_stock(st, e, stock, M, Q(0), count, L, R, W) ==
          (born_energy, born_momentum)
end
@testset "Mixed and extreme prior impact moments" begin
    for T in (Float32, Float64),
        seed = 1:64,
        pattern in (:rest, :mixed, :subnormal, :huge),
        count in (1, 3)

        physical(T, seed, pattern; count)
    end
end
@testset "All positive areas, zero gaps and the upper endpoint" begin
    for T in (Float32, Float64)
        section = H._ionizing_es_cross_section(
            T,
            (; energy = (0, 1, 2, 3, 4), cross_section = (1, 0, 0, 0, 1), above_table = :zero),
        )
        st = (; factors = ((T(-1), T(1)), (T(1), T(4))), cross_section = section, E_iz = T(1 / 8))
        test(mean, uniform) = H._ionizing_es_check_earlier_area(
            st,
            Q(2),
            2,
            Q(0),
            (Q(0), Q(0), Q(0)),
            2Q(mean),
            uniform,
        )
        @test test(2, false) === nothing
        @test_throws "available cross section" test(2, true)
        @test test(4, true) === nothing
        @test test(1 // 2, true) === nothing
        @test_throws "available cross section" test(5, false)
    end
end
function row(T, k, n)
    ps = ParticleSet{1,T}(n; q = k, m = k < 0 ? 1 : 4)
    ps.id .= (k < 0 ? 0 : n) .+ (1:n)
    ps.x[1] .= (1:n) ./ (2n)
    ps.v[2] .= T.(1:n) ./ T(n) .+ T(2)
    ps.weight .= T(1 / 8)
    ps
end
function mixed(T, n, table)
    g = FourierGrid((4,), (one(T),))
    streams = ((; fraction = 1, velocity = (0, 0, 0)), (; fraction = 1, velocity = (0, 0.5, 0)))
    section = table ? (; energy = (0, 0.25, 1), cross_section = (8, 8, 8), above_table = :hold) : 8
    species = [row(T, k, n) for k in (-1, 1)]
    st = IonizingElectrostaticPIC(
        g,
        species;
        neutral_streams = streams,
        neutral_inventory = 8,
        E_iz = 1 // 8,
        cross_section = section,
        rng = Xoshiro(821),
        impact_recoil = (neutral_mass = 5, electron_fraction = 0.4),
    )
    return init!(st, species), species
end
@testset "Exact continuation for nonuniform incident and target populations" begin
    for T in (Float32, Float64), table in (false, true)
        run = mixed(T, 16, table)
        foreach(_ -> step!(run..., T(1 / 128)), 1:2)
        st = run[1]
        @test st.total.events > st.last.events > 0
        @test all(x -> x > 0, st.stream_history.used)
        @test st.nextid == 33 + 2 * st.total.events
        if T == Float64 && table
            f = ARGS[2]
            mkpath(f)
            save_checkpoint(joinpath(f, "state"), run...)
            archive_run(joinpath(f, "archive"), run...; rng_seed = 821)
        end
        mktempdir() do dir
            raw = joinpath(dir, "raw")
            arc = joinpath(dir, "arc")
            save_checkpoint(raw, run...)
            archive_run(arc, run...; rng_seed = 821)
            dest1, dest2 = mixed(T, 1, table), mixed(T, 1, table)
            load_checkpoint!(dest1..., raw)
            load_archive!(dest2..., arc)
            for r in (run, dest1, dest2)
                step!(r..., T(1 / 256))
            end
            state = H._checkpoint_state(run...)
            if T == Float64 && table
                serialize(joinpath(ARGS[2], "expected"), state)
            end
            for r in (dest1, dest2)
                replay = H._checkpoint_state(r...)
                for field in keys(state)
                    @test isequal(getfield(state, field), getfield(replay, field))
                end
            end
        end
    end
end
