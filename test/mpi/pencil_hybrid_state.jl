# What the hybrid model on 4 ranks refuses. Every rank must learn of an error that one rank
# finds, and no rank may then change its part of the model. The other file, pencil_hybrid.jl,
# tests the physics.
using HybridPlasmaPIC, Test, Main.TestSupport
include("../support/pencil_fields.jl")
include("../support/pencil_particles.jl")
include("../support/pencil_hybrid.jl")
include("../models/support/saved_states.jl")
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const FLOOR = 0.05 # No cell of the plasma has a smaller density.
const TANK = (energy = 1 / 8, polarity = -1)
const PULSE = (times = (0, 1 / 32, 1), gains = (1, -1 / 2, 2))
const SCHEDULE = (times = (0, 5 / 64, 1 / 8), powers = (0, 1, 1 / 2))

advance!(model, dt = 1 / 16; NB = 3) = step!(model, model.owners, dt; NB)
start!(model) = init!(model, model.owners)

"Return a model of the plasma after some steps."
function started(closure; steps = 1, options...)
    model = start!(divided(share(ions()), closure; nfloor = FLOOR, options...))
    foreach(_ -> advance!(model), 1:steps)
    return model
end
# One model for each kind of electrons.
const ALONG = (κ_parallel = 0.1, κ_perpendicular = 0.02)
isothermal(; options...) = started(IsothermalElectrons(0.3); options...)
adiabatic(; options...) = started(EvolvingElectrons(5 / 3); options...)
resistive(; options...) = started(TransportElectrons(7 / 5); η = 0.02, options...)
aligned(; options...) = started(FieldAlignedConductingElectrons(5 / 3; ALONG...); options...)
capped(; options...) = started(
    FieldAlignedFluxLimitedConductingElectrons(5 / 3; ALONG..., electron_mass = 0.1);
    options...,
)
gyrotropic(; options...) = started(EvolvingCGLElectrons(0.1); options...)

"Return everything that a call of the model can change."
state(model) = contents(
    EXT._pencil_hybrid_checkpoint_live_fields(model),
    EXT._pencil_hybrid_saved_clock(model),
    model.owners,
)

directions(κ...) = (; electron_conductivity_axes = κ)
tensor(κ) = (; electron_conductivity_tensor = κ)
# Each of these breaks one condition only: that of a diagonal entry, of one of the three minors
# or of the determinant.
const INDEFINITE = (
    [0 0 0; 0 0 0; 0 0 -1],
    [4 2 0; 2 0.25 0; 0 0 0],
    [4 0 2; 0 0 0; 2 0 0.25],
    [0 0 0; 0 4 2; 0 2 0.25],
    [1 -0.6 -0.6; -0.6 1 -0.6; -0.6 -0.6 1],
)

@testset "Every rank learns of an argument that one rank refuses" begin
    grid, mine, cold = pencils(), share(ions()), IsothermalElectrons(0.3)
    build(physics = HybridModel(cold); cells = grid, species = mine, options...) =
        distributed_hybrid(cells, species, physics; options...)
    physics(message, bad) = on_rank(1, message) => () -> build(faulty(bad, HybridModel(cold)))
    antenna(message, bad) = on_rank(1, message) => () -> build(; antenna = faulty(bad, WAVE))
    conducting(κ) = HybridModel(ConductingElectrons(5 / 3; κ))
    heat(message, bad; κ = 0) =
        on_rank(1, message) => () -> build(conducting(κ); faulty(bad, (;))...)
    positional(closure; η = 0.0, nfloor = 1.0) = HybridModel(closure, η, 0.0, nfloor, 0.0)
    electrons = [population(1; q = -1, m = 1)]
    check_inputs(
        on_rank(1, "nearest rounding") => () -> without_subnormals(build),
        on_rank(1, "must be CIC(), TSC() or PCS()") => () -> build(; shape = faulty(NGP(), CIC())),
        on_rank(1, "a Vector of 3D ParticleSets") =>
            () -> build(; species = faulty(Tuple(mine), mine)),
        on_rank(1, "requires an ion species") => () -> build(; species = faulty(mine[1:0], mine)),
        on_rank(1, "requires positive ion charge") =>
            () -> build(; species = faulty(electrons, mine)),
        on_rank(1, "configuration differs") =>
            () -> build(HybridModel(cold; nfloor = faulty(1 / 2, 1))),
        physics("requires HybridModel", cold),
        physics("Te must be finite and nonnegative", HybridModel(IsothermalElectrons{Float64}(-1))),
        physics("supported grid-precision electron", HybridModel(PolytropicElectrons(1, 1, 5 / 3))),
        physics("supported grid-precision electron", HybridModel(EvolvingElectrons(5.0f0 / 3))),
        physics("ηH = de2 = 0", HybridModel(cold; ηH = 0.1)),
        physics("ηH = de2 = 0", HybridModel(cold; de2 = 0.1)),
        physics("requires TransportElectrons or ConductingElectrons", HybridModel(cold; η = 0.1)),
        physics("nfloor must be finite and positive", positional(cold; nfloor = 0.0)),
        physics("η must be finite and non-negative", positional(TransportElectrons(); η = -1.0)),
        antenna("needs mode, cosine and sine", 1),
        antenna("needs mode, cosine and sine", (; WAVE.mode, WAVE.cosine)),
        antenna("needs mode, cosine and sine", (; WAVE..., phase = 1)),
        antenna("must contain three integers", (; WAVE..., mode = (1, 1))),
        antenna("odd-derivative band on axis 1", (; WAVE..., mode = (-3, 0, 0))),
        antenna("odd-derivative band on axis 3", (; WAVE..., mode = (0, 0, 2))),
        antenna("finite grid-precision triples", (; WAVE..., cosine = (0.1f0, 0.2f0, 0.3f0))),
        antenna("finite grid-precision triples", (; WAVE..., sine = (0.1, NaN, 0.3))),
        antenna("requires a finite reservoir", (; WAVE..., reservoir_power = 1)),
        heat("ConductingElectrons with zero scalar κ", directions(1, 1, 1); κ = 0.1),
        heat("requires three real coefficients", directions(1, 1)),
        heat("must be finite and non-negative", directions(1, -1, 1)),
        heat("was lost on conversion", directions(1, big"1e-400", 1)),
        heat("must be 3 by 3", tensor(ones(2, 2))),
        heat("requires three real rows", tensor(1)),
        heat("must be finite and real", tensor([1 0 0; 0 Inf 0; 0 0 1])),
        heat("must be symmetric", tensor([1 1 0; 0 1 0; 0 0 1])),
        heat("underflows at grid precision", tensor([1 0 0; 0 1 0; 0 0 big"1e-400"])),
        map(κ -> heat("must be positive semidefinite", tensor(κ)), INDEFINITE)...,
        heat("either conductivity axes or a tensor", (; directions(1, 1, 1)..., tensor(1)...)),
    )

    # These are the largest modes on both sides.
    for mode in ((2, 2, 1), (-2, -2, -1))
        @test build(; antenna = (; WAVE..., mode)) isa EXT.DistributedHybrid
    end

    # The configuration is valid, but the numbers of one rank leave the range of Float64. The mode
    # along the third axis belongs to rank 0. Each of these antennas has its peak at the second of
    # the five cells along the second axis, which rank 1 holds.
    rows = pencils(; process_grid = (4, 1))
    peak(size, turn) = (;
        mode = (0, 1, 0),
        cosine = 1e308 .* (size * cospi(turn), 0, 0),
        sine = 1e308 .* (size * sinpi(turn), 0, 0),
    )
    idle = isothermal(; steps = 0, antenna = (; mode = (0, 0, 0)))
    check_inputs(
        on_rank(0, "lost a normalized Fourier mode") =>
            () -> build(conducting(0); directions(1e10, 1e10, 1e-320)...),
        on_rank(1, "exceeds grid range") =>
            () -> build(; cells = rows, antenna = peak(1.85, 2 / 5)),
        on_rank(1, "finite stored curl") =>
            () -> build(; cells = rows, antenna = peak(1.6, -1 / 10)),
        "inactive antenna must have zero curl" =>
            () -> EXT._pencil_antenna_check_curl(idle._antenna, ([1.0], [0.0], [0.0])),
    )
end

@testset "A refused call changes nothing on any rank" begin
    model = resistive(; antenna = (;))
    before, unready = state(model), divided(share(ions()), IsothermalElectrons(0.3))
    check_inputs(
        on_rank(1, "real dt and integer NB") => () -> advance!(model, faulty("1", 1 / 8)),
        on_rank(1, "nonzero dt must survive") =>
            () -> advance!(isothermal(), faulty(big"1e-400", 0)),
        on_rank(1, "real dt and integer NB") => () -> advance!(model; NB = faulty(3.0, 3)),
        on_rank(1, "NB must be a positive integer") => () -> advance!(model; NB = faulty(0, 3)),
        on_rank(1, "requires finite dt") => () -> advance!(model, faulty(NaN, 1 / 8)),
        on_rank(1, "requires nonnegative dt") => () -> advance!(model, faulty(-1, 1 / 8)),
        on_rank(1, "not resolved") => () -> advance!(model, faulty(1e-308, 1 / 8)),
        on_rank(1, "does not advance the clock") => () -> advance!(model, faulty(1e-18, 1 / 8)),
        on_rank(1, "originally finite and nonnegative") =>
            () -> advance!(model, faulty(-big"1e-400", 0)),
        on_rank(1, "must survive grid conversion") => () -> advance!(model, faulty(big"1e-400", 0)),
        on_rank(1, "configuration differs") => () -> advance!(model, faulty(1 / 32, 1 / 16)),
        on_rank(1, "NB must be an integer") => () -> recommended_dt(model; NB = faulty(1.0, 1)),
        on_rank(1, "NB must be a positive") => () -> recommended_dt(model; NB = faulty(0, 1)),
        "EvolvingCGLElectrons" => () -> gyrotropic_electron_pressures(model),
        "EvolvingCGLElectrons" => () -> gyrotropic_electron_diagnostics(model),
        "no configured antenna" => () -> antenna_work(isothermal()),
        "initialize distributed hybrid before use" => () -> advance!(unready),
        # Nine particles leave some cells empty. Both messages of the ranks name the density.
        "density" => () -> start!(divided(share(ions()[2:2]), IsothermalElectrons(0.3))),
    )
    @test advance!(model, 0) === model
    @test isempty(differences(state(model), before))

    lose!(m) = foreach(pop!, (columns(m.owners[1])..., m.owners[1].id))
    leave!(m) = m.owners[1].x[2][1] += LENGTHS[2] / 2 # Rank 1 holds the cells with small y.
    set!(value, field) = parent(field)[1] = value # Change the first cell of this rank.
    demagnetize!(m) = foreach(B -> set!(0, B), m.fields.B)
    magnetize!(m) = set!(9, m.fields.B[1])
    compress!(m) = set!(0.4, m.fields.pe)
    pause!(m) = advance!(m, 0)
    diagnose(m) = hybrid_diagnostics(m, m.owners)
    store(m) = in_directory(directory -> save_mpi_checkpoint(directory, m))
    driven(; tank...) = isothermal(; antenna = (; tank...))
    for (message, operation, damaged, damage!) in (
        # Rank 1 finds these errors.
        (on_rank(1, "count changed"), advance!, isothermal(), lose!),
        (on_rank(1, "factors changed"), advance!, isothermal(), m -> m.owners[2].q = 3),
        (on_rank(1, "anchor owner"), advance!, isothermal(), leave!),
        (on_rank(1, "anchor owner"), diagnose, isothermal(), leave!),
        (on_rank(1, "anchor owner"), store, isothermal(), leave!),
        (on_rank(1, "clock is invalid"), advance!, isothermal(), m -> m.step[] = -1),
        (on_rank(1, "distributed hybrid clock"), advance!, isothermal(), m -> m.time[] = 1.0),
        (on_rank(1, "at least nfloor"), advance!, isothermal(), m -> set!(0.04, m.fields.n)),
        (on_rank(1, "fields disagree"), advance!, resistive(), m -> set!(9, m.fields.E[2])),
        (on_rank(1, "must be finite"), start!, isothermal(), m -> set!(Inf, m.fields.B[2])),
        (on_rank(1, "nonnegative"), start!, adiabatic(), m -> set!(-1, m.fields.pe)),
        (on_rank(1, "strictly positive"), start!, gyrotropic(), m -> set!(0, m.fields.cgl_dp)),
        (on_rank(1, "below minimum_B"), start!, gyrotropic(), demagnetize!),
        (on_rank(1, "nonzero magnetic direction"), start!, aligned(), demagnetize!),
        (on_rank(1, "nonzero magnetic direction"), start!, capped(), demagnetize!),
        (on_rank(1, "field update"), antenna_work, driven(; reservoir = TANK), magnetize!),
        # These compare sums over all ranks, so every rank finds the error.
        ("all warm or all cold", start!, capped(), m -> set!(0, m.fields.pe)),
        ("differs from its thermal history", pause!, adiabatic(), compress!),
        ("differs from its thermal history", advance!, adiabatic(), compress!),
        ("differs from its thermal history", diagnose, adiabatic(), compress!),
        ("differs from its thermal history", store, adiabatic(), compress!),
        ("their energy history", gyrotropic_electron_diagnostics, gyrotropic(), compress!),
        ("carried magnetic field", antenna_work, driven(), magnetize!),
        ("carried magnetic field", store, driven(), magnetize!),
    )
        RANK == 1 && damage!(damaged)
        held = state(damaged)
        @test_throws message operation(damaged)
        @test isempty(differences(state(damaged), held))
    end

    # No stored field may hold a value that is not finite.
    for m in (resistive(), gyrotropic()), field in EXT._pencil_hybrid_field_arrays(m.fields)
        cells = parent(field)
        value = cells[1]
        RANK == 1 && (cells[1] = NaN)
        @test_throws on_rank(1, "must be finite") advance!(m)
        cells[1] = value
    end
end

@testset "Hybrid time starts at zero and advances once per interval" begin
    message = "distributed hybrid clock is inconsistent"
    model = isothermal()
    check_manifest(model, message => put(nextfloat, :time))
    model.time[] = 1.0
    before = state(model)
    @test_throws message hybrid_diagnostics(model, model.owners)
    @test_throws message advance!(model, 0)
    in_directory() do dir
        @test_throws message save_mpi_checkpoint(dir, model)
    end
    @test isempty(differences(state(model), before))

    # The first interval must itself admit a resolved half kick. The last
    # interval fits in both clocks, but only the larger sum is reachable.
    h = 2floatmin()
    check_manifest(
        isothermal(; steps = 2),
        message => record -> merge(record, (time = prevfloat(2h), last_dt = h)),
    )
    for T in (Float32, Float64)
        small = 2floatmin(T)
        @test isnothing(EXT._pencil_hybrid_clock(2small, 2, small))
        @test_throws message EXT._pencil_hybrid_clock(prevfloat(2small), 2, small)
    end
end

@testset "A restart repeats the run and refuses inconsistent files" begin
    antenna = (; envelope = PULSE, reservoir = TANK, reservoir_power = SCHEDULE)
    fresh(; steps = 0) = capped(; steps, η = 0.02, shape = PCS(), antenna)
    model = fresh()
    before, drive = state(model), model._antenna
    changed = "linear schedule knots or exposure prefix changed"
    in_directory() do dir
        file = save_mpi_checkpoint(dir, model)
        manifest = read(file)
        for (values, reason) in (
            (drive.envelope.prefix, changed),
            (drive.supply_power.prefix, changed),
            (drive.configuration.envelope.gains, "envelope differs from its knots"),
            (drive.configuration.reservoir_power.powers, "supply differs from its schedule"),
        )
            original = values[2]
            values[2] = faulty(original + 1, original)
            message = on_rank(1, reason)
            check_inputs(
                message => () -> advance!(model),
                message => () -> advance!(model, 0),
                message => () -> antenna_work(model),
                message => () -> save_mpi_checkpoint(dir, model),
                message => () -> load_mpi_checkpoint!(model, dir),
            )
            values[2] = original
            @test isempty(differences(state(model), before))
            @test read(file) == manifest
        end
    end
    # Change the first cell of a saved field, or an entry of a history.
    function cell(change, path...)
        return put(:fields, path...) do values
            values = copy(values)
            values[1] = change(values[1])
            values
        end
    end
    heat(change, path...) = put(change, :electron_thermal, path...)
    source(change, path...) = put(change, :antenna_source, path...)
    check_restart(
        fresh,
        advance!;
        refused = [
            on_rank(1, "at least nfloor") => cell(zero, :n),
            on_rank(1, "force fields disagree") => cell(raise, :E, 1),
            on_rank(1, "finite and nonnegative") => cell(-, :pe),
            "differs from its thermal history" => cell(raise, :pe),
            "represented field update" => cell(raise, :antenna_before, 1),
        ],
        refused_manifests = [
            "requires the typed clock" => record -> merge(record, (; step = float(record.step))),
            "requires its exact thermal history" => heat(-, :initial_energy),
            "Joule work identity differs" => heat(raise, :last, :magnetic_joule_work),
            "thermal work identity differs" => heat(raise, :last, :rate_work),
            "conduction work identity differs" => heat(raise, :cumulative, :conduction_work),
            "conductive entropy is invalid" => heat(-, :last, :conductive_entropy),
            "first distributed thermal receipt" => heat(raise, :cumulative, :induction_defect),
            "invalid distributed hybrid antenna source" => source(_ -> 1 // big(0), :integral),
            "differs from the main clock" => source(raise, :time_before),
            "does not close on its source interval" => source(raise, :work, :total),
            "energy or polarity history" => source(-, :reservoir, :polarity_before),
            "energy or polarity history" => source(zero, :reservoir, :polarity_after),
        ],
    )

    # Some checks depend on the number of steps.
    quarter(ledger) = map(work -> work / 4, ledger)
    tenfold(x) = 10x
    check_manifest(
        fresh(; steps = 2),
        "Joule heating is smaller than its last step" => heat(quarter, :cumulative),
        "entropy is smaller than its last step" => heat(tenfold, :last, :conductive_entropy),
    )
    check_manifest(
        fresh(),
        "unadvanced distributed thermal history" => heat(raise, :last, :induction_defect),
        "initial distributed hybrid antenna history" => source(raise, :work, :total),
    )
    check_manifest(
        gyrotropic(),
        "invalid distributed gyrotropic initial energy" => heat(-, :initial_energy),
        "invalid distributed gyrotropic work receipt" => heat(raise, :last, :rk_defect),
        "first distributed gyrotropic receipt" => heat(raise, :last, :strain_work),
    )
    check_manifest(
        gyrotropic(; steps = 0),
        "unadvanced distributed gyrotropic history" => heat(raise, :last, :strain_work),
    )
    # Before the first step, the antenna has no earlier field.
    early = fresh()
    RANK == 1 && (parent(early._antenna.reservoir.before[1])[1] = 1)
    @test_throws on_rank(1, "pre-source fields must be empty") antenna_work(early)
end

@testset "A silent antenna changes nothing and keeps its energy" begin
    silence = (times = (0, 1), gains = (0, 0))
    silent, plain = isothermal(; antenna = (; envelope = silence, reservoir = TANK)), isothermal()
    everything(model) = contents(model.fields, model.owners)
    @test isempty(differences(everything(silent), everything(plain)))
    work = antenna_work(silent)
    @test (work.total, work.last_magnetic_impulse) == (0, 0)
    @test (work.reservoir_energy, work.reservoir_polarity) == (TANK.energy, TANK.polarity)
end

@testset "A model moves only to one with the same physics" begin
    ideal, slices = EvolvingElectrons(5 / 3), pencils(; process_grid = (1, 4))
    source = adiabatic(; antenna = (;))
    target(closure = ideal; grid = slices, nfloor = FLOOR, antenna = (;), options...) =
        divided(without_particles(ions()), closure; grid, nfloor, antenna, options...)
    move!(target, source = source) = () -> repartition_hybrid!(target, source)
    reversed = MPI.Comm_split(MPI.COMM_WORLD, 0, -RANK) # The ranks in reverse order.
    policies = "matching physical and source policies"
    conducting = ConductingElectrons(5 / 3; κ = 0)
    warm = started(conducting; heat = directions(0.1, 0, 0))
    check_inputs(
        "identical or congruent communicators" =>
            move!(target(; grid = pencils(; comm = reversed))),
        policies => move!(target(EvolvingElectrons(7 / 5))),
        policies => move!(target(; nfloor = 0.04)),
        policies => move!(target(; shape = TSC())),
        policies => move!(target(; antenna = nothing)),
        policies => move!(target(; antenna = (; mode = (1, 1, 1)))),
        policies =>
            move!(target(conducting; antenna = nothing, heat = directions(0, 0.1, 0)), warm),
        "independent source and destination particles" => move!(source),
    )
    # The histories are compared when all fields have arrived. The target must not hold them yet.
    destination = target()
    before = state(destination)
    RANK == 1 && (parent(source.fields.pe)[1] *= 2)
    @test_throws "differs from its thermal history" move!(destination)()
    @test isempty(differences(state(destination), before))
end
