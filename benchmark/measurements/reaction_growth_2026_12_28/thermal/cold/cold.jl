include(
    joinpath(
        pwd(),
        "benchmark",
        "measurements",
        "reaction_growth_2026_12_28",
        "thermal",
        "startup.jl",
    ),
)
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
function fresh(T, moving, table, count)
    g = FourierGrid((4,), (one(T),))
    ps = [ParticleSet{1,T}(count; q = -1, m = 1), ParticleSet{1,T}(count; q = 1, m = 4)]
    for (s, p) in enumerate(ps)
        p.x[1] .= T[(2k - 1) / 8 for k = 1:count]
        p.id .= count * (s - 1) .+ (1:count)
        p.weight .= one(T)
    end
    u = T(moving ? 1 : 0)
    ps[1].v[2] .= u + 1
    cross_section =
        table ? (energy = (0, 1 // 2, 1), cross_section = (64, 64, 0), above_table = :zero) : T(64)
    st = IonizingElectrostaticPIC(
        g,
        ps;
        neutral_inventory = T(8),
        cross_section,
        E_iz = 0,
        neutral_velocity = (zero(T), u, zero(T)),
        rng = Xoshiro(17),
    )
    return init!(st, ps), ps
end
function decide(st, ps, file, ck, archived)
    if archived
        save_run(file, ck, capture_metadata(rng_seed = 17))
    else
        serialize(file, ck)
    end
    before = H._checkpoint_state(st, ps)
    try
        archived ? load_archive!(st, ps, file) : load_checkpoint!(st, ps, file)
        @test isequal(H._checkpoint_state(st, ps), ck)
        return true
    catch err
        @test err isa ArgumentError
        @test isequal(H._checkpoint_state(st, ps), before)
        @test !st.busy[]
        println(sprint(showerror, err))
        return false
    end
end
function samples(T, moving, table, count, dir, results)
    target = T(moving ? 1 : 0)
    run = fresh(T, moving, table, count)
    step!(run..., one(T))
    ck = H._checkpoint_state(run...)
    @test ck.last.events == count
    @test iszero(ck.last.kinetic_loss) && all(iszero, ck.last.recoil)
    @test all(==(target + one(T)), ck.inner.species[1].v[2][1:count])
    for (name, first) in (
        (:original, target + one(T)),
        (:zero_relative_speed, target),
        (:too_fast, target + 2one(T)),
    )
        copy = deepcopy(ck)
        copy.inner.species[1].v[2][1] = first
        # Independent threshold and table support at the stored relative speed.
        w = Q(first) - Q(target)
        allowed = w^2 > 0 && (!table || w^2 / 2 < 1)
        for archived in (false, true)
            accepted =
                decide(fresh(T, moving, table, count)..., joinpath(dir, "restore"), copy, archived)
            result = (; T, moving, table, count, name, archived, allowed, accepted)
            push!(results, result)
            println(result)
            flush(stdout)
        end
    end
end
results = Any[]
@testset "Cold scalar and table eligibility at multiple births" begin
    mktempdir() do dir
        for T in (Float32, Float64),
            moving in (false, true),
            table in (false, true),
            count in (2, 1)

            samples(T, moving, table, count, dir, results)
        end
    end
    println(
        "physical accepted ",
        count(r -> r.allowed && r.accepted, results),
        " / ",
        count(r -> r.allowed, results),
    )
    println(
        "impossible accepted ",
        count(r -> !r.allowed && r.accepted, results),
        " / ",
        count(r -> !r.allowed, results),
    )
    @test all(r -> r.accepted == r.allowed, results)
end
