# Restarts, rejected steps and invalid input of the model with electrons and optional ions.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/four_cells.jl")
include("support/saved_states.jl")

function fresh(Model; mobile = true, seed = 1, counts = (6, 6), options...)
    g = cells(Model)
    species = scattered(Xoshiro(seed), g, 4; counts)[1:(1+mobile)]
    es = Model(g, 1; mi = 4, mobile, c = 16, relativistic = true, n_sub = 2, options...)
    randn!(Xoshiro(seed), magnetic(es)[3])
    return init_empic!(es, species...), species...
end

const DAMAGES = [
    "missing required fields" => state -> Base.structdiff(state, (; mi = 0)),
    "collection destination" => state -> (; state..., particle_layout = :collection),
    "checkpoint integrator" => put(:empic, :integrator),
    "shape type" => put(TSC(), :shape),
    "mi type" => put(4.0f0, :mi),
    "n0 must be" => put(-1.0, :n0),
    "c must be" => put(0.0, :c),
    "mi must be" => put(Inf, :mi),
    "relativistic must be a Bool" => put(1, :relativistic),
    "mobile must be a Bool" => put(1, :mobile),
    "ion mobility does not match" => put(false, :mobile),
    "n_sub must be a positive Int" => put(0, :n_sub),
    "last_sub_dt type" => put(0.125f0, :last_sub_dt),
    "between zero and last_dt" => put(1.0, :last_sub_dt),
    "zero before stepping and positive afterward" => put(0.0, :last_sub_dt),
    "inconsistent with its completed clock" => put(1 / 16, :time),
    "with q = -1" => state -> put(state.ions, :electrons)(state),
    "checkpoint electrons: particle" => put(16.0, :electrons, :v, 1, 1),
    "requires ion particles" => put(nothing, :ions),
    "must equal the EMPIC constructor" => put(5.0, :mi),
    "checkpoint ions: particle" => put(16.0, :ions, :v, 1, 1),
    "ion storage must be independent" => state -> put(state.electrons.x, :ions, :x)(state),
]
# A restart replaces all settings and particles of the model, here also their number.
const OTHER = (; seed = 2, counts = (4, 9), n0 = 3, c = 8, relativistic = false, n_sub = 1)
advance!(es, species...) = step_empic!(es, species..., es.step[] == 0 ? 1 / 4 : 1 / 8)

const CASES = [(Model, mobile) for Model in (EMPIC1D, EMPIC) for mobile in (false, true)]
@testset "A restart repeats the run and refuses damaged files $case" for case in CASES
    Model, mobile = case
    runs = [fresh(Model; mobile, options...) for options in ((;), OTHER, OTHER)]
    original, refused = first(runs), case == (EMPIC1D, true) ? DAMAGES : []
    check_restart(() -> popfirst!(runs), advance!; refused)
    before = saved_state(original...)
    step_empic!(original..., 0)
    @test isempty(differences(saved_state(original...), before))
end

@testset "A restart needs fitting particles" begin
    es, electrons, ions = fresh(EMPIC1D)
    still, plane = first(fresh(EMPIC1D; mobile = false)), ParticleSet{2,Float64}(6; q = -1)
    saved, fixed = H._checkpoint_state(es, electrons, ions), H._checkpoint_state(still, electrons)
    load(run...) = () -> H._restore_checkpoint_state!(run...)
    check_inputs(
        "electrons do not match" => load(es, plane, ions, saved),
        "requires destination ions" => load(es, electrons, saved),
        "requires destination ions" => load(es, electrons, plane, saved),
        "must be independent" => load(es, ions, ions, saved),
        "does not restore ion" => load(still, electrons, ions, fixed),
        "cannot contain ion" => load(still, electrons, put(saved.electrons, :ions)(fixed)),
    )
end

@testset "Rejected steps and invalid input $Model" for Model in (EMPIC1D, EMPIC)
    # The electrons have already moved when the light ions reach the speed of light.
    es, electrons, ions = light = fresh(Model)
    step_empic!(light..., 1 / 4)
    es.mi = ions.m = 1e-300
    fill!(electric(es)[1], 1)
    check_rejected(() -> step_empic!(light..., 1 / 4), "subluminal velocity domain", light...)

    es, electrons, ions = fresh(Model)
    function particles(; speed = 0, options...)
        ps = ParticleSet{length(es.g.n),Float64}(6; options...)
        foreach(x -> fill!(x, 0), ps.x)
        fill!(ps.v[2], speed)
        return ps
    end
    function with(; last_dt = 0, options...)
        model = Model(es.g, 6; mi = 4, mobile = true, c = 16, relativistic = true, options...)
        model.last_dt[] = last_dt
        return model
    end
    start(e, i = nothing) = () -> init_empic!(with(), e, i)
    advance(dt; e = electrons, i = ions, m = es) = () -> step_empic!(m, e, i, dt)
    halted, minced, blind = with(), with(; n_sub = typemax(Int)), with()
    halted.n_sub, electric(blind)[2][1] = 0, NaN
    check_inputs(
        "n_sub must be" => () -> with(; n_sub = 0),
        "n0 must be" => () -> with(; n0 = -1),
        "c must be" => () -> with(; c = 0),
        "mi must be" => () -> with(; mi = Inf),
        "requires an ion ParticleSet in init_empic!" => start(electrons),
        "with q = -1" => start(ions, ions),
        "with m = 1" => start(particles(; q = -1, m = 2), ions),
        "with q = 1" => start(electrons, electrons),
        "with m > 0" => start(electrons, particles(; m = -1)),
        "must equal the EMPIC constructor" => start(electrons, particles(; m = 5)),
        "init_empic!: particle" => start(particles(; speed = 16, q = -1), ions),
        "init_empic! ion species" => start(electrons, particles(; speed = 16, m = 4)),
        "requires an ion ParticleSet in step_empic!" => advance(1; i = nothing),
        "with q = -1" => advance(1; e = ions),
        "must equal the EMPIC constructor" => advance(1; i = particles(; m = 5)),
        "step_empic!: particle" => advance(1; e = particles(; speed = 16, q = -1)),
        "step_empic! ion species" => advance(1; i = particles(; speed = 16, m = 4)),
        "requires finite dt" => advance(Inf),
        "requires nonnegative dt" => advance(-1),
        "step_empic! requires dt = 0 or" => advance(floatmin()),
        "before conversion" => advance(big"1e-400"),
        "before conversion" => advance(prevfloat(BigFloat(2floatmin()))),
        "substep dt/n_sub requires dt = 0 or" => advance(2floatmin()),
        "must be representable and positive" => advance(2floatmin(); m = minced),
        "n_sub must be" => advance(1; m = halted),
        "input values must be finite" => advance(1 / 8; m = blind),
        "inconsistent with its phase" => advance(1; m = with(; last_dt = 1)),
    )
end

@testset "Only true zero may skip the first collection push" begin
    T = Float32
    g = FourierGrid((3,), (3.0f0,))
    limit = Float64(2floatmin(T))
    for M in (EMPIC1D, EMPIC)
        species = [ParticleSet{1,T}(1; q, m = 1) for q in (-1, 1)]
        st = init_empic!(M(g, species; c = 1), species)
        tiny = ldexp(1.0, -151)
        for duration in (tiny, -tiny, prevfloat(limit))
            check_rejected(
                () -> step_empic!(st, species, duration),
                "before conversion",
                st,
                species,
            )
        end
        @test step_empic!(st, species, -0.0) === st
        @test iszero(st.step[])
    end
    @test H._require_resolved_dt("probe", T(limit), limit) == T(limit)
    @test H._require_resolved_dt("probe", T(limit), nextfloat(limit)) == T(limit)
end
