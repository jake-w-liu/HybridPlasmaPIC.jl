using HybridPlasmaPIC, Random, Serialization, Test
include(joinpath(pwd(), "test", "support", "TestSupport.jl"))
using Main.TestSupport
@show VERSION Threads.nthreads()
length(ARGS) == 2 && ARGS[1] in ("save", "read") || error("expected save or read and a directory")
function model(which)
    g = FourierGrid((4,), (1.0,))
    ps = [ParticleSet{1,Float64}(2; q, m) for (q, m) in ((-2.0^-60, 1), (2.0^-60, 4))]
    e, i = ps
    e.x[1] .= [1 / 16, 5 / 16]
    i.x[1] .= e.x[1] .+ 1 / 2
    e.v[2] .= 1
    e.id .= [2, 1]
    i.id .= [3, 4]
    e.weight .= i.weight .= 1
    cfg = if which === :common
        (
            neutral_inventory = 2,
            cross_section = 2.0^20,
            recombination = (rate = 2.0^20, weight = 1.0, rng = Xoshiro(8)),
        )
    elseif which === :exhaust
        (
            neutral_inventory = 8,
            neutral_thermal_energy = 0,
            cross_section = 1.0,
            neutral_exhaust = (times = (1.0, 2.0), rates = (1.0, 1.0)),
        )
    elseif which === :feed
        feed = (
            rate = (times = (0.0, 1.0, 2.0), rates = (0.0, 1.0, 0.0)),
            velocity = (0.03, 0.1, 0),
            thermal_energy_per_neutral = 1 / 8,
        )
        (
            neutral_inventory = 128,
            neutral_thermal_energy = 2,
            cross_section = 1 / 64,
            neutral_exhaust = 1 / 16,
            neutral_feed = feed,
        )
    else
        streams = which === :stream ? ((fraction = 1, velocity = (0, 0, 0)),) : nothing
        (
            neutral_inventory = 2,
            cross_section = 2.0^20,
            neutral_streams = streams,
            impact_recoil = (neutral_mass = 5.0, electron_fraction = 0.4),
        )
    end
    st = IonizingElectrostaticPIC(g, ps; rng = Xoshiro(12), E_iz = 1 / 8, cfg...)
    init!(st, ps)
    return st, ps
end
function replay(which, n)
    path = joinpath(ARGS[2], "old_$(which)_$n.raw")
    step(st, ps) = step!(st, ps, 1 / 64)
    next(st, ps) = step!(st, ps, 1 / 8)
    if ARGS[1] == "save"
        st, ps = model(which)
        foreach(_ -> step(st, ps), 1:n)
        save_checkpoint(path, st, ps)
        archive_run(path * ".archive", st, ps; rng_seed = 12)
        next(st, ps)
        save_checkpoint(path * ".next", st, ps)
        @show which n st.total.events
    else
        for (file, load!) in ((path, load_checkpoint!), (path * ".archive", load_archive!))
            st, ps = model(which)
            load!(st, ps, file)
            @test isempty(
                differences(
                    contents(deserialize(path)),
                    contents(HybridPlasmaPIC._checkpoint_state(st, ps)),
                ),
            )
            next(st, ps)
            @test isempty(
                differences(
                    contents(deserialize(path * ".next")),
                    contents(HybridPlasmaPIC._checkpoint_state(st, ps)),
                ),
            )
        end
    end
end
@testset "historical restarts" begin
    for which in (:common, :exhaust, :feed, :impact, :stream), n in (2, 9)
        replay(which, n)
    end
end
