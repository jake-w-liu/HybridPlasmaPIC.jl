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

function known(T, drift, stream, partial)
    g = FourierGrid((4,), (one(T),))
    u = T(drift)
    ps = [ParticleSet{1,T}(4; q = -1, m = 1), ParticleSet{1,T}(4; q = 1, m = 4)]
    for (s, p) in enumerate(ps)
        p.weight .= partial ? (s == 1 ? [1, 2, 1, 2] : [2, 1, 2, 1]) : [1, 1, 1, 1]
        p.x[1] .= T[1/8, 3/8, 5/8, 7/8]
        p.id .= 4 * (s - 1) .+ (1:4)
    end
    vel = (zero(T), u, zero(T))
    source =
        stream ? (neutral_streams = ((fraction = 1, velocity = vel),),) : (neutral_velocity = vel,)
    ps[1].v[2] .= partial ? T[u, u+5, u, u+5] : T[u, u+T(2)^32, u, u+T(2)^32]
    rec = partial ? (rate = T(128), policy = :unequal_weight, rng = Xoshiro(73)) : nothing
    st = IonizingElectrostaticPIC(
        g,
        ps;
        neutral_inventory = T(8),
        cross_section = T(64),
        E_iz = 12,
        rng = Xoshiro(17),
        recombination = rec,
        source...,
    )
    init!(st, ps)
    return st, ps
end
function run_check(T, drift, stream, partial, dir, results)
    run = known(T, drift, stream, partial)
    step!(run..., one(T))
    ck = H._checkpoint_state(run...)
    state = partial ? ck.source : ck
    @test state.last.events == 2
    cases = Any[(:original, ck, true)]
    if partial
        @test state.last.kinetic_loss == 24
        @test state.last.recoil == (0, 8, 0)
        @test state.inner.species[1].v[2][1:2] == [T(drift) + 1, T(drift) + 1]
        for (tag, change) in (
            (:short_recoil, (recoil = (Q(0), Q(6), Q(0)),)),
            (:short_loss, (kinetic_loss = Q(22),)),
        )
            wrong = merge(state.last, change)
            edited = merge(state, (total = wrong, last = wrong))
            push!(cases, (tag, merge(ck, (source = edited,)), false))
        end
    else
        @test iszero(state.last.kinetic_loss) && all(iszero, state.last.recoil)
        # Every primary retained its precise incident speed if the total kinetic drop was zero.
        bad = deepcopy(ck)
        bad.inner.species[1].v[2][2] = T(drift)
        push!(cases, (:zero_loss_ineligible, bad, false))
        bad = deepcopy(ck)
        bad.inner.species[1].v[2][2] = T(drift) + 5
        push!(cases, (:zero_loss_wrong_cooling, bad, false))
    end
    for (tag, file, allowed) in cases, archived in (false, true)
        dst = known(T, drift, stream, partial)
        accepted = decide(dst..., joinpath(dir, "restore"), file, archived)
        result = (; T, drift, stream, partial, tag, archived, allowed, accepted)
        push!(results, result)
        println(result)
        flush(stdout)
    end
end
results = Any[]
@testset "Known velocity, loss and recoil" begin
    mktempdir() do dir
        for T in (Float32, Float64),
            partial in (true, false),
            drift in (0, 1),
            stream in (false, true)

            run_check(T, drift, stream, partial, dir, results)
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
    @test count(r -> r.accepted != r.allowed, results) == 0
end
