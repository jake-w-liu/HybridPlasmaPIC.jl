function joint(law, T)
    g = FourierGrid((4,), (one(T),))
    ps = map([(-1, 1), (1, 4)]) do (q, m)
        v = ParticleSet{1,T}(2; q, m)
        v.id .= (q > 0 ? 2 : 0) .+ (1:2)
        v.x[1] .= T.([1 / 4, 3 / 4])
        v.v[2] .= T[1, 2]
        v.weight .= 1
        v
    end
    gas = (;
        neutral_inventory = 2,
        cross_section = law,
        E_iz = 1 // 8,
        rng = Xoshiro(3),
        neutral_streams = (
            (; fraction = 1, velocity = (0, 0, 0)),
            (; fraction = 1, velocity = (0, 1, 0)),
        ),
        impact_recoil = (neutral_mass = 5, electron_fraction = 0.4),
    )
    st = init!(IonizingElectrostaticPIC(g, ps; gas...), ps)
    st, ps
end
function gap(T)
    area =
        (a, b, c, d) ->
            (; energy = (0, 0.25, 0.5, 1), cross_section = (a, b, c, d), above_table = :zero)
    gas = joint(area(2^20, 2^20, 2^20, 2^20), T)
    step!(gas..., T(1 / 16))
    @assert gas[1].stream_history.targets == [1, 2]
    step!(gas..., T(1 / 16))
    state = H._checkpoint_state(gas...)
    @assert (state.total_impact.available + state.total.binding) / 2 == 5 // 12
    dest = joint(area(2^20, 0, 0, 2^20), T)
    damaged = (; state..., cross_section = H._checkpoint_state(dest...).cross_section)
    for (label, func) in (
        (:original, H._prior_restore_checkpoint_state!),
        (:candidate, H._restore_checkpoint_state!),
    )
        try
            func(dest..., damaged)
            @test label == :original
            println((; T, label, gap = :accepted))
        catch err
            err isa ArgumentError || rethrow()
            @test label == :candidate && occursin("available cross section", err.msg)
            println((; T, label, gap = :refused, err.msg))
        end
    end
end
gap(Float32)
gap(Float64)
function zerocase(T)
    g = FourierGrid((4,), (one(T),))
    ps = map([(-1, 1), (1, 4)]) do (q, m)
        v = ParticleSet{1,T}(1; q, m)
        v.id[1] = q > 0 ? 2 : 1
        v.x[1][1] = T(1 / 4)
        v.v[2][1] = one(T)
        v.weight[1] = one(T)
        v
    end
    st = init!(
        IonizingElectrostaticPIC(
            g,
            ps;
            neutral_inventory = 1,
            cross_section = 2^20,
            E_iz = 1 // 8,
            rng = Xoshiro(2),
        ),
        ps,
    )
    step!(st, ps, T(1 / 16))
    step!(st, ps, T(1 / 16))
    record = H._checkpoint_state(st, ps)
    @assert record.total.events == 1 && record.last.events == 0
    broken = (; record..., total = (; record.total..., recoil = (Q(0), Q(0), Q(0))))
    for (label, func) in (
        (:original, H._prior_restore_checkpoint_state!),
        (:candidate, H._restore_checkpoint_state!),
    )
        try
            func(st, ps, broken)
            @test label == :original
            println((; T, label, zero_recoil = :accepted))
        catch err
            err isa ArgumentError || rethrow()
            @test label == :candidate && occursin("single cooling loss", err.msg)
            println((; T, label, zero_recoil = :refused, err.msg))
        end
    end
end
zerocase(Float32)
zerocase(Float64)
