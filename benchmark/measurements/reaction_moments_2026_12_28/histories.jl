using HybridPlasmaPIC, Random, Serialization, LinearAlgebra, Test
include(joinpath(pwd(), "test/support/TestSupport.jl"))
using .TestSupport
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
const original = first(ARGS) == "original"
println(
    "Julia ",
    VERSION,
    " threads ",
    Threads.nthreads(),
    " BLAS ",
    BLAS.get_num_threads(),
    " build=",
    first(ARGS),
)
function fresh(mode)
    n = mode == :null ? 2 : 4
    ps = [ParticleSet{1,Float64}(1; q, m = q == -1 ? 1.0 : 4.0) for q in (-1, 1)]
    for p in eachindex(ps)
        ps[p].weight[1] = 1
        ps[p].id[1] = p
        ps[p].x[1][1] = 0.125
    end
    ps[1].v[2][1] = 2
    config = (; neutral_inventory = 1, cross_section = 2.0^20, E_iz = 0.125, rng = Xoshiro(3))
    if mode == :moving
        config = (; config..., neutral_velocity = (0.0, 0.25, 0.0))
    elseif mode == :streams
        config = (; config..., neutral_streams = ((fraction = 1.0, velocity = (0.0, 0.0, 0.0)),))
    elseif mode == :impact || mode == :impact_streams
        config = (; config..., impact_recoil = (neutral_mass = 5, electron_fraction = 0.4))
        mode == :impact_streams && (
            config = (;
                config...,
                neutral_streams = ((fraction = 1.0, velocity = (0.0, 0.25, 0.0)),),
            )
        )
    elseif mode == :zero
        config = (; config..., E_iz = 0.0)
    end
    st = IonizingElectrostaticPIC(FourierGrid((n,), (1.0,)), ps; config...)
    init!(st, ps)
    return st, ps
end
function checks(mode)
    model = fresh(mode)
    step!(model..., 0.0625)
    step!(model..., 0.0625)
    s = H._checkpoint_state(model...)
    @test s.total.events == 1 && s.last.events == 0
    tests = [
        :phase => merge(
            s,
            (total = merge(s.total, (birth_phase_momentum = (Q(1000), Q(0), Q(0)),)),),
        ),
        :recoil => merge(s, (total = merge(s.total, (recoil = (Q(1000), Q(0), Q(0)),)),)),
        :field => merge(
            s,
            (total = merge(s.total, (field_rounding = mode == :null ? Q(-1) : Q(-1 // 3),)),),
        ),
    ]
    push!(tests, :cooling => merge(s, (total = merge(s.total, (kinetic_loss = Q(1000),)),)))
    hasproperty(s, :bath_work) && push!(tests, :bath_work => merge(s, (bath_work = Q(1000),)))
    mktempdir() do tmp
        file = joinpath(tmp, "receipt")
        archive_run(file, model...; rng_seed = 3)
        meta = load_archive(file).meta
        for (test, broken) in tests
            for raw in (true, false)
                dest = fresh(mode)
                old = saved_state(dest...)
                raw ? serialize(file, broken) : H.save_run(file, broken, meta)
                load! = raw ? load_checkpoint! : load_archive!
                if original
                    load!(dest..., file)
                    @test isempty(
                        differences(contents(H._checkpoint_state(dest...)), contents(broken)),
                    )
                else
                    @test_throws ArgumentError load!(dest..., file)
                    @test isempty(differences(saved_state(dest...), old))
                end
            end
        end
    end
    println(
        mode,
        " ",
        length(tests),
        " changes x raw and archive",
        original ? " accepted" : " rejected atomically",
    )
end
@testset "round-trip" begin
    for mode in (:cold, :null, :zero, :moving, :streams, :impact, :impact_streams)
        checks(mode)
    end
end
