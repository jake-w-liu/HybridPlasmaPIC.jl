include(joinpath(pwd(), "benchmark/measurements/reaction_growth_2026_12_28/begin.jl"))
include(joinpath(pwd(), "benchmark/source_restart.jl"))
function stage(T, mode, source)
    g = FourierGrid((4,), (one(T),))
    ps = pair(g, 3; q = T(2^-60), speed = 0, charge = false)
    e, i = ps
    e.x[1] .= T[1/8, 3/8, 3/8]
    i.x[1] .= T[1/8, 7/8, 7/8]
    e.v[2][2:3] .= T(2)
    if mode == :exhaustion
        i.id[1] = typemax(UInt64) - 2
    end
    rr = (
        rate = T(2^20),
        policy = :unequal_weight,
        rng = Xoshiro(11),
        neutral_transport = :ballistic,
    )
    inventory = mode == :debit ? 1 : 16
    st = IonizingElectrostaticPIC(
        g,
        ps;
        neutral_inventory = inventory,
        E_iz = T(1 / 8),
        cross_section = source,
        rng = Xoshiro(17),
        recombination = rr,
    )
    init!(st, ps)
    return st, ps
end
@testset "A183 late exhaustion after recombination" begin
    for T in (Float32, Float64), mode in (:exhaustion, :debit)
        source = T(2^20)
        ref = stage(T, mode, source)
        cut = stage(T, mode, zero(T))
        step!(cut..., T(1 / 16))
        @test first(cut).recombination.last.events == 1
        @test length(last(cut)[1].id) == 2
        @test first(cut).nextid == first(ref).nextid
        trial = stage(T, mode, source)
        original = deepcopy(H._checkpoint_state(trial...))
        for _ = 1:2
            err = try
                step!(trial..., T(1 / 16))
                nothing
            catch ex
                ex
            end
            @test err isa Union{ArgumentError,OverflowError}
            @show T mode err
            @test same(original, H._checkpoint_state(trial...))
            @test !first(trial).busy[]
        end
        for h in T[0, 2.0^-40, 2.0^-39, 2.0^-39]
            step!(ref..., h)
            step!(trial..., h)
            @test same(H._checkpoint_state(ref...), H._checkpoint_state(trial...))
        end
        for (save, load) in ((save_checkpoint, load_checkpoint!), (archive_run, load_archive!))
            file = joinpath(TMP, string(mode, "-", T))
            save === archive_run ? save(file, trial...; rng_seed = 17) : save(file, trial...)
            resumed = stage(T, mode, source)
            load(resumed..., file)
            @test same(H._checkpoint_state(ref...), H._checkpoint_state(resumed...))
            step!(resumed..., T(2.0^-38))
            fresh = stage(T, mode, source)
            H._restore_checkpoint_state!(fresh..., deepcopy(H._checkpoint_state(ref...)))
            step!(fresh..., T(2.0^-38))
            @test same(H._checkpoint_state(fresh...), H._checkpoint_state(resumed...))
        end
    end
end
envcheck()
