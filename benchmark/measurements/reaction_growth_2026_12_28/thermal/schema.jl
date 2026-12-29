include("startup.jl")
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
function law(version, hit)
    T = Float64
    rng = Xoshiro(1)
    z = ntuple(k -> randn(rng, T), 3)
    u = map(q -> -(T(1.5) * q), z)
    true_u = map((d, x) -> T(Q(d) + Q(x) * 3 / 2), u, z)
    s = sum(abs2, map(Q, true_u))
    area = T(128 / sqrt(Float64(s)))
    table = (energy = (0.0, 1.0), cross_section = (area, area), above_table = :hold)
    D = version in (55, 56, 59, 60) ? 2 : 1
    g = FourierGrid(ntuple(i -> 2, D), ntuple(i -> one(T), D))
    ps = [ParticleSet{D,T}(1; q = -1, m = 1), ParticleSet{D,T}(1; q = 1, m = 3)]
    for (j, p) in enumerate(ps)
        p.id[1] = UInt64(j)
        for c = 1:D
            p.x[c][1] = T(1 / 4)
        end
        p.weight[1] = one(T)
    end
    hit || foreach(c -> ps[1].v[c][1] = true_u[c], 1:3)
    settings = if version >= 53
        row = (inventory = T(64), velocity = u, thermal_energy = T(864))
        flow = version >= 57 ? :ballistic_moments : nothing
        (neutral_cell_baths = fill(row, 2^D), neutral_cell_bath_transport = flow)
    else
        pulse = (times = (1 / 64, 1 / 16, 1 / 8), rates = (0, 2, 0))
        v = version in 35:40 ? version - 16 : version
        rate = v in (23, 24) ? pulse : T(4)
        feed =
            v in 21:24 ? (rate = rate, velocity = u, thermal_energy_per_neutral = T(13.5)) : nothing
        drain = version in 35:40 ? T(0.5) : nothing
        scatter = if version == 4
            (nσ = one(T), mass = T(4), velocity = (0.0, 0.0, 0.0), rng = Xoshiro(8))
        elseif version == 5
            (
                inventory = T(64),
                cross_section = one(T),
                mass = T(4),
                velocity = (0.0, 0.0, 0.0),
                thermal_energy = zero(T),
                rng = Xoshiro(8),
            )
        else
            nothing
        end
        (
            neutral_inventory = T(64),
            neutral_velocity = u,
            neutral_thermal_energy = T(864),
            neutral_feed = feed,
            neutral_exhaust = drain,
            elastic_neutral = scatter,
        )
    end
    st = IonizingElectrostaticPIC(
        g,
        ps;
        settings...,
        E_iz = T(s / 4),
        cross_section = iseven(version) ? table : area,
        rng = Xoshiro(1),
    )
    return (init!(st, ps), ps), true_u
end
@testset "Active thermal policy by reader schema" begin
    for version in [19:24; 35:40; 53:60; 4; 5], hit in (true, false)
        (run, target) = law(version, hit)
        step!(run..., 1.0)
        saved = H._checkpoint_state(run...)
        raw = version in (4, 5) ? saved.ionization : saved
        println((; version, hit, events = run[1].last.events, tag = raw.source_policy))
        flush(stdout)
        @test saved.schema_version === version
        @test raw.source_policy === :maxwellian_resolved_thermal_drift_v1
        @test run[1].last.events == hit
        @test run[1].nextid == (hit ? 5 : 3)
        if hit
            @test all(p -> map(last, p.v) == target, run[2])
        end
        dest, _ = law(version, hit)
        H._restore_checkpoint_state!(dest..., deepcopy(saved))
        @test isequal(H._checkpoint_state(dest...), saved)
        for t in (0.0, 1 / 16)
            step!(run..., t)
            step!(dest..., t)
            @test isequal(H._checkpoint_state(dest...), H._checkpoint_state(run...))
        end
    end
end
@show Sys.maxrss()
