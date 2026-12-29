import Serialization
using HybridPlasmaPIC, Random, Test
@assert realpath(pkgdir(HybridPlasmaPIC)) == realpath(pwd())
println("Julia ", VERSION, " package ", pkgdir(HybridPlasmaPIC));
flush(stdout);
include(joinpath(pkgdir(HybridPlasmaPIC), "test/integrators/support/ionizing.jl"))
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
function make(kind)
    g = FourierGrid((4, 2), (1.0, 1.0))
    speed = (1, 0, 0)
    w = kind == :disconnected ? [0.5, 0, 0, 2, 0, 0, 0, 0] : [1, 1, 1, 1, 0, 0, 0, 0]
    options =
        kind == :stock ?
        (
            neutral_cells = [(inventory = x, velocity = speed) for x in w],
            neutral_cell_transport = :ballistic_periodic,
        ) :
        (
            neutral_cell_baths = [(inventory = x, velocity = speed, thermal_energy = 0) for x in w],
            neutral_cell_bath_transport = :ballistic_moments,
        )
    return started(
        g,
        together(g, [(1 / 8, 1 / 4)]; speed = 0, weight = 1 / 4);
        options...,
        cross_section = CERTAIN,
        E_iz = 0,
        rng = Xoshiro(9),
    )
end
function damage(s, kind)
    bad = deepcopy(s)
    i = kind == :disconnected ? 7 : 2
    if kind == :stock
        b, a = bad.cell_transport_opening, bad.cell_reservoir_phase.opening
        b[i] += b[3]
        b[3] = Q(0)
        a[i+1] += a[4]
        a[4] = Q(0)
        println("stock prior ", s.cell_transport_opening, " -> ", b)
    else
        b, a = bad.cell_bath_transport_opening, bad.cell_bath_remaining
        parcel(m) = (mass = m, energy = m / 2, momentum = (deepcopy(m), Q(0), Q(0)))
        b[i] = parcel(b[i].mass + b[3].mass)
        b[3] = parcel(Q(0))
        a[i+1] = parcel(a[i+1].mass + a[4].mass)
        a[4] = parcel(Q(0))
        println(
            "moment prior ",
            getfield.(s.cell_bath_transport_opening, :mass) ./ 5,
            " -> ",
            getfield.(b, :mass) ./ 5,
        )
    end
    return bad
end
const fix = only(ARGS) == "fixed"
@assert fix || only(ARGS) == "baseline"
signature(r) =
    deepcopy((H._checkpoint_state(r...), electrostatic_diagnostics(r...), rand(copy(first(r).rng))))
function trial(kind)
    actual = make(kind)
    foreach(_ -> step!(actual..., 1 / 4), 1:3)
    saved = H._checkpoint_state(actual...)
    previous = signature(actual)
    bad = damage(saved, kind)
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(raw, actual...)
        archive_run(arc, actual...; rng_seed = 9)
        changed, other = raw * ".test", arc * ".test"
        Serialization.serialize(changed, bad)
        H.save_run(other, bad, H.load_run(arc).meta)
        step!(actual..., 1 / 4)
        @test first(actual).last.events == 1
        @test first(actual).nextid == (kind == :disconnected ? 7 : 11)
        for (reader, path, edited) in
            ((load_checkpoint!, raw, changed), (load_archive!, arc, other))
            copyrun = make(kind)
            start = signature(copyrun)
            if fix
                reason = kind == :disconnected ? "region's mass" : "concentrate or dilute"
                @test_throws reason reader(copyrun..., edited)
                @test isequal(signature(copyrun), start)
            else
                reader(copyrun..., edited)
                step!(copyrun..., 1 / 4)
                @test first(copyrun).last.events == 0
                @test first(copyrun).nextid + 2 == first(actual).nextid
            end
            reader(copyrun..., path)
            @test isequal(signature(copyrun), previous)
            step!(copyrun..., 1 / 4)
            @test isequal(signature(copyrun), signature(actual))
            println((;
                kind,
                reader,
                fix,
                events = first(actual).last.events,
                next = first(actual).nextid,
            ))
        end
    end
end
@testset "A withdrawal cannot create stock or transfer it to another row" begin
    for kind in (:disconnected, :stock, :moments)
        trial(kind)
        flush(stdout)
    end
end
