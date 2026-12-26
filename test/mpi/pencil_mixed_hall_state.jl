# What the open Hall model on 4 ranks refuses, and how it continues from its files. Every rank must
# learn of an error that one rank finds, and no rank may then change its part of the model.
using HybridPlasmaPIC, Test, Main.TestSupport
include("../support/pencil_fields.jl")
include("../support/pencil_particles.jl")
include("../support/pencil_mixed_hall.jl")
include("../models/support/saved_states.jl")
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

# A model without options, one whose lower wall absorbs a part of each ion, and one with all laws.
# Its thermostat is so fast that the controller must divide each step.
const COLD, WARM = IsothermalElectrons(0.3), EvolvingElectrons(3 / 2)
const CLOSED = OpenHallReservoir(1.0, -1.0, 0.0) # Its ions move away from the plasma.
const SOURCE = OpenHallReservoir(0.5, 2.0, 0.5; weight = 1 / 32)
const FLUX = (; outward_flux = (intercept = 0.01, slope = -0.5))
const BATH = (coefficient = 0.1, temperature = 0.4, heat_capacity = 0.5)
const RATE = [40 + 10cos(i + j) for i = 1:7, j = 1:6]
const LAWS = (
    targets = ((0.5, 0.7), (0.6, 0.8)),
    sat_speeds = (0.5, 0.0),
    electron_conductivity = 0.02,
    electron_thermal_bath = (FLUX, BATH),
    electron_temperature_relaxation = (rate = RATE, temperature = 0.4),
    ion_boundary = (:absorbing, 1 / 4),
    ion_sheath_potential = (0, 0.6),
    sources = ((SOURCE, CLOSED), (SOURCE, CLOSED)),
    namespaces = (0, 7),
    reservoir_seed = 1,
    max_births = 100,
    max_particles = 1000,
    max_draws = 1000,
    max_levels = 3,
    field_rtol = 1e-2,
    pressure_rtol = 0.1,
)
plain(; options...) = divided(PLANE, COLD; options...)
partial(; options...) = plain(; ion_boundary = (1 / 4, :specular), options...)
complete(; grid = PLANE, closure = WARM, options...) = divided(grid, closure; LAWS..., options...)

advance!(sim, dt = 1 / 32) = step!(sim, dt)
state(sim) = contents(mixed_hall_pic_state(sim))
store(sim) = in_directory(directory -> save_mpi_checkpoint(directory, sim))

@testset "Models that are refused" begin
    op, n = distributed_mixed_shock_operators(PLANE...), first(PLANE)
    field, pressure = owned(seed_field(n), op), only(owned((seed_pressure(n),), op))
    ideal(closure = COLD; nfloor = FLOOR, options...) = HybridModel(closure; nfloor, options...)
    build(physics = ideal(); ions = share(bounded_plasma(PLANE)), B = field, options...) =
        distributed_mixed_hall_pic(op, physics, ions, B; options...)
    refused(message, physics = ideal(); options...) =
        at_fault(message, () -> build(faulty(physics, ideal()); faulty(values(options), (;))...))
    control(message; options...) = refused(message; max_levels = 1, options...)
    warm(message; options...) =
        at_fault(message, () -> divided(PLANE, WARM; faulty(values(options), (;))...))
    check_inputs(
        refused("requires a HybridModel", COLD),
        refused("must be CIC(), TSC() or PCS()"; shape = NGP()),
        refused("without stored pressure requires", ideal(WARM)),
        refused("without stored pressure requires", ideal(IsothermalElectrons(0.3f0))),
        refused("without stored pressure requires"; INFLOW...),
        refused("with stored pressure requires", ideal(WARM); pressure),
        refused("with stored pressure requires"; pressure, INFLOW...),
        map(name -> refused("η=ηH=de2=0", ideal(; name => 0.1)), (:η, :ηH, :de2))...,
        refused("must be a tuple of 3"; B = field[1:2]),
        refused("grid-precision particle"; ions = [ParticleSet{2,Float32}(1; q = 1, m = 1)]),
        refused("nfloor must be finite and positive", HybridModel(COLD, 0.0, 0.0, 0.0, 0.0)),
        refused("one left and one right face law"; ion_boundary = :absorbing),
        refused("configuration differs"; rtol = 1e-12),
        refused("tolerances require max_levels"; field_atol = 0.1),
        refused("max_levels must be a nonnegative"; max_levels = -1),
        refused("exceeds checked segment-count range"; max_levels = 62),
        control("field_rtol must be real"; field_rtol = "1"),
        control("define a positive gate"; field_rtol = 1),
        control("define a positive gate"; field_rtol = 0),
        control("define a positive gate"; field_rtol = big"1e-400", field_atol = 1),
        control("define a positive gate"; field_atol = big"1e-400"),
        control("require evolving electron pressure"; pressure_atol = 0.1),
        warm("tolerance disappears"; max_levels = 1, pressure_rtol = big"1e-400"),
        warm("tolerance disappears"; max_levels = 1, pressure_atol = big"1e-400"),
        warm("must be strictly positive"; pressure = zeros(n)),
        "complete ion density at least nfloor" => () -> build(ideal(; nfloor = 100)),
        "projected B state constraint" => () -> build(; state_rtol = 1e-30),
    )
end

@testset "Calls that are refused" begin
    sim = advance!(plain())
    before = state(sim)
    move(message, dt) = at_fault(message, () -> advance!(sim, faulty(dt, 1 / 32)))
    check_inputs(
        move("timestep must be real", "1"),
        move("originally finite and nonnegative", NaN),
        move("originally finite and nonnegative", -big"1e-400"),
        move("disappears in grid precision", big"1e-400"),
        move("not resolved", 1e-308),
        move("does not advance the clock", 1e-18),
        move("configuration differs", 1 / 64),
        at_fault("nearest rounding", () -> without_subnormals(() -> store(sim))),
        at_fault("a nonempty string", () -> save_mpi_checkpoint(faulty("", "files"), sim)),
        at_fault(
            "repartition must be Bool",
            () -> load_mpi_checkpoint!(sim, "files"; repartition = faulty(1, true)),
        ),
    )
    @test advance!(sim, 0) === sim
    @test isempty(differences(state(sim), before))

    # Matching clocks alone cannot authorize different sequences of collectives.
    single, controlled = plain(), plain(; max_levels = 1)
    mixed = faulty(controlled, single)
    initial = state(mixed)
    @test_throws on_rank(1, "configuration differs") advance!(mixed)
    @test isempty(differences(state(mixed), initial))

    # The user can change the arrays of the model, although they are meant to be read only.
    rush!((; species)) = foreach(v -> v[1] = floatmax(), species[1].v)
    kick!((; species)) = species[1].v[1][1] += 1
    thin!((; fields)) = parent(fields.n)[1] = 0.04
    for (message, operation, damage!) in (
        (on_rank(1, "velocity is outside the finite stored range"), advance!, rush!),
        (on_rank(1, "density must be at least nfloor"), advance!, thin!),
        (on_rank(1, "density is below nfloor"), store, thin!),
        ("work or exit balance does not close", advance!, kick!),
        ("inventory differs from its exact total", store, kick!),
    )
        damaged = advance!(plain())
        RANK == 1 && damage!(mixed_hall_pic_state(damaged))
        held = state(damaged)
        @test_throws message operation(damaged)
        @test isempty(differences(state(damaged), held))
    end
end

# Each of these makes another model of the one with all laws.
const HEAVY = bounded_plasma(PLANE)
HEAVY[2].m = 5
const CHANGES = (
    grid = (first(PLANE), (3.0, 4.3)),
    closure = EvolvingElectrons(5 / 3),
    nfloor = 0.04,
    ions = HEAVY,
    shape = TSC(),
    targets = ((0.5, 0.7), (0.6, 0.9)),
    sat_speeds = (0.4, 0.0),
    electron_inflow_pressure = (0.3, 0.1),
    electron_conductivity = 0.03,
    electron_thermal_bath = (FLUX, (; BATH..., heat_capacity = 0.6)),
    electron_temperature_relaxation = (rate = RATE .+ 1, temperature = 0.4),
    ion_boundary = (:absorbing, 1 / 2),
    ion_sheath_potential = (0, 0.5),
    max_ion_wall_contacts = 100,
    sources = ((SOURCE, CLOSED), (CLOSED, CLOSED)),
    reservoir_seed = 2,
    max_births = 99,
    max_particles = 999,
    max_draws = 999,
    max_levels = 4,
    field_rtol = 0.02,
    field_atol = 0.1,
    pressure_rtol = 0.2,
    pressure_atol = 0.1,
    rtol = 1e-12,
    atol = 1e-12,
    work_rtol = 1e-12,
    work_atol = 1e-12,
    state_rtol = 1e-12,
    state_atol = 1e-12,
)

@testset "A file fits only a model with the same physics" begin
    in_directory() do directory
        path = save_mpi_checkpoint(directory, complete())
        # The guide explains the numbers of the formats.
        @test saved_manifest(path).configuration.schema == 18170
        for name in keys(CHANGES)
            other = complete(; name => CHANGES[name])
            @testset let name = name
                @test_throws "differs from the destination" load_mpi_checkpoint!(other, directory)
            end
        end
    end
end

@testset "Every earlier Hall step must resolve its half steps" begin
    for T in (Float32, Float64)
        # The first addition disappears on adding 1/8. Its exact duration is
        # allowed for a single advance, but is two ticks off the controller grid.
        tiny, dt = nextfloat(2floatmin(T)), T(1 / 8)
        elapsed = Rational{BigInt}(tiny) + Rational{BigInt}(2dt)
        single = (; dt)
        controlled = (; dt, controller = (level = 0,))
        @test EXT._mixed_pic_checkpoint_elapsed_matches(elapsed, 2dt, 3, single)
        @test !EXT._mixed_pic_checkpoint_elapsed_matches(elapsed, 2dt, 3, controlled)
    end
    # After 2^24 minimum Float32 steps the clock spacing doubles. Two further
    # additions must advance the clock by at least two of the new spacings.
    count, shortest = 1 << 24, 2floatmin(Float32)
    turn = count * shortest
    field = (dt = 2shortest,)
    @test EXT._mixed_pic_checkpoint_clock_interval(nextfloat(turn, 2), count + 2, field)
    @test !EXT._mixed_pic_checkpoint_clock_interval(nextfloat(turn), count + 2, field)
end

@testset "A restart repeats the run and refuses inconsistent files" begin
    phase(change, path...) = put(change, :phase, path...)
    report(change, path...) = phase(change, :report, path...)
    field(change, path...) = report(change, :field, path...)
    heat(change, path...) = field(change, :thermal, path...)
    three(rows) = rows[1:3]
    # Reverse the injected normal momentum and compensate in the kick.
    # The kinetic bounds and the aggregate momentum balance still hold.
    function reversed_births(record)
        incoming = record.phase.report.born[1].momentum[1]
        flipped = report(-, :born, 1, :momentum, 1)(record)
        return report(p -> p + 2incoming, :kick_momentum, 1)(flipped)
    end
    function reversed_exits(record)
        outgoing = record.phase.report.exits[1].momentum[1]
        flipped = report(-, :exits, 1, :momentum, 1)(record)
        return report(p -> p - 2outgoing, :kick_momentum, 1)(flipped)
    end
    check_restart(
        plain,
        advance!;
        refused_manifests = [
            "first-step duration differs" => field(x -> x / 2, :dt),
            "exit momentum must point out" => reversed_exits,
        ],
    )
    check_restart(
        partial,
        advance!;
        refused_manifests = [
            "one partial wall row per species and face" => report(three, :ion_wall),
            "receipt violates its face law" => report(raise, :ion_wall, 1, :incident_mass),
        ],
    )

    # Change the first entry of an array in the file of a rank.
    function entry(change, path...)
        return put(path...) do values
            values = copy(values)
            values[1] = change(values[1])
            values
        end
    end
    double(x) = 2x
    check_restart(
        complete,
        advance!;
        refused = [
            on_rank(1, "rank, layout or phase differs") => put(raise, :step),
            on_rank(1, "three ordinary magnetic arrays") => put(B -> B[1:2], :B),
            on_rank(1, "does not match the local pencil") => put(b -> b[:, 1:1], :B, 2),
            on_rank(1, "strictly positive stored electron pressure") => entry(-, :pressure),
            on_rank(1, "crosses a finite") => entry(_ -> Inf, :B, 2),
            on_rank(1, "nonzero normal face values") => entry(raise, :B, 1),
            on_rank(1, "population order differs") => put(sets -> sets[1:1], :species),
            on_rank(1, "ordinary populations with exact q/m") => put(raise, :species, 1, :q),
            on_rank(1, "weights must be finite and nonnegative") => entry(-, :species, 1, :weight),
            on_rank(1, "anchor owner") => entry(y -> y + 2.1, :species, 1, :x, 2),
            # These compare sums over all ranks, so every rank finds the error.
            "unique" => put(ids -> [ids[2]; ids[2:end]], :species, 1, :id),
            "exceed the saved reservoir phase" => entry(id -> id + 2^20, :species, 1, :id),
            "inventory differs from its exact total" => entry(raise, :species, 1, :v, 1),
            "magnetic energy differs from its last report" => entry(raise, :B, 2),
            "electron energy differs from its last report" => entry(raise, :pressure),
            "B state constraint" => entry(-, :B, 2),
        ],
        refused_manifests = [
            "step must be nonnegative" => phase(-, :step),
            "cannot carry physical event energy" => phase(zero, :totals, :count),
            "global reservoir population limit" => phase(n -> n + 1000, :totals, :count),
            "elapsed duration must be nonnegative" => phase(-, :reservoir_phase, :elapsed),
            "ID phase is out of range" => phase(zero, :reservoir_phase, :initial_next_index, 1),
            "face carry differs" => phase(raise, :reservoir_phase, :alpha, 1),
            "next ID differs" => phase(raise, :reservoir_phase, :next_index, 1),
            "nonnegative exact boundary heat time" => phase(-, :heat_phase, :elapsed),
            "heat and reservoir clocks differ" => phase(raise, :heat_phase, :elapsed),
            "first heat duration differs from its clock" => phase(double, :time),
            "cannot accrue on an empty interval" =>
                phase(raise, :heat_phase, :cumulative, :represented_inward, 2),
            "first thermostat work differs" => phase(raise, :thermostat_cumulative, :heating),
            "positive grid-precision step duration" => field(-, :dt),
            "level is outside its limits" => field(raise, :controller, :segments),
            "gates are inconsistent" => field(raise, :controller, :error),
            "gates are inconsistent" => field(x -> x + 1 // 3, :controller, :tolerance),
            "gates are inconsistent" =>
                field(zero, :controller, :pressure_tolerance) ∘
                field(zero, :controller, :pressure_error),
            "thermostat violates its interval bound" =>
                field(zero, :controller, :level) ∘ field(one, :controller, :segments),
            "nonnegative exact magnetic energies" => field(-, :magnetic_energy_before),
            "magnetic ledger identities" => field(raise, :field, :raw_power),
            "magnetic face work differs" => field(raise, :faces, :outward_poynting, 1),
            "SAT work on a disabled face" =>
                field(raise, :faces, :ideal_sat_work, 2) ∘
                field(lower, :faces, :sat_rounding_work, 2),
            "SAT work exceeds its target bound" =>
                field(raise, :faces, :ideal_sat_work, 1) ∘
                field(lower, :faces, :sat_rounding_work, 1),
            "positive exact electron energies" => heat(-, :energy_before),
            "electron energy change differs" => heat(raise, :energy_after),
            "thermal ledger does not balance" => heat(raise, :ledger, :pressure_work),
            "conduction balance is inconsistent" => heat(-, :conduction, :ideal_entropy),
            "directional heat is negative" => heat(-, :thermostat, :heating),
            "boundary heat identities" => heat(raise, :boundary_heat, :storage_defect, 1),
            "disagrees with its face law" =>
                heat(raise, :boundary_heat, :ideal_removed, 1) ∘
                heat(raise, :boundary_heat, :ideal_outward, 1) ∘
                heat(raise, :boundary_heat, :storage_defect, 1),
            # The bath starts with the energy 0.2, so it cannot give one to the plasma.
            "positive accepted endpoint energies" =>
                heat(raise, :boundary_heat, :ideal_inward, 2) ∘
                heat(lower, :boundary_heat, :ideal_outward, 2) ∘
                heat(lower, :boundary_heat, :storage_defect, 2) ∘
                heat(lower, :ledger, :spatial_defect) ∘
                phase(raise, :heat_phase, :cumulative, :inward, 2),
            "one exit total per species and face" => report(three, :exits),
            # The upper wall repels all protons.
            "zero-mass exchange carries charge" =>
                report(raise, :exits, 2, :count) ∘ report(raise, :exits, 2, :charge),
            "differ from species factors" => report(raise, :exits, 1, :charge),
            "one birth receipt per species and face" => report(three, :born),
            "differs from its elapsed face flux" => report(raise, :born, 1, :count),
            "birth or draw count differs" => report(zero, :reservoir_draws),
            "births or draws differ" => report(lower, :reservoir_draws),
            "births or draws differ" => reversed_births,
            "birth energy differs from its receipt" => report(raise, :ion_energy_injected),
            "one sheath wall row per species and face" => report(three, :ion_wall),
            "reversible work do not close" => report(raise, :ion_wall, 4, :sheath_work),
            "inventory and work do not close" => report(raise, :kick_work),
        ],
    )

    # Some checks depend on the number of steps.
    check_manifest(
        complete(),
        "step zero must have zero time" => phase(raise, :time),
        "heat phase must be empty" => phase(raise, :heat_phase, :cumulative, :inward, 2),
        "initial thermostat heat must be zero" => phase(raise, :thermostat_cumulative, :heating),
        "inventory differs from its exact total" => phase(raise, :totals, :count),
        "disagree with the seed IDs" =>
            phase(raise, :reservoir_phase, :initial_next_index, 1) ∘
            phase(raise, :reservoir_phase, :next_index, 1),
    )
    check_manifest(
        advance!(advance!(complete())),
        "boundary heat time differs from its clock" => phase(double, :time),
        "boundary heat time differs from its clock" => phase(nextfloat, :time),
    )
    # At 1/16 even the next lower clock cannot reach this time by adding the shortest step.
    check_manifest(
        advance!(advance!(plain())),
        "last duration cannot reach its clock" => field(_ -> 2floatmin(), :dt),
        "last duration cannot reach its clock" =>
            field(_ -> 2floatmin(), :dt) ∘ phase(_ -> 2floatmin(), :time),
    )
    # Without a finite bath the controller compares two grids. The field gate
    # here is absolute and the pressure gate scales with a stored magnitude.
    controls = (max_levels = 3, field_rtol = 0.0, field_atol = 0.1, pressure_rtol = 0.1)
    check_manifest(
        advance!(divided(PLANE, WARM; controls...)),
        "gates are inconsistent" => field(raise, :controller, :tolerance),
        "gates are inconsistent" => field(x -> x + 1 // 3, :controller, :pressure_tolerance),
        "gates are inconsistent" => field(x -> one(x) / 3000, :controller, :error),
        "gates are inconsistent" => field(x -> one(x) / 3000, :controller, :pressure_error),
        "gates are inconsistent" =>
            field(zero, :controller, :pressure_tolerance) ∘
            field(zero, :controller, :pressure_error),
    )
    # This wall only takes heat, so none can have entered through it.
    outward = (; outward_flux = (intercept = 0.01, slope = 0.5))
    both(change) =
        phase(change, :heat_phase, :cumulative, :inward, 1) ∘
        phase(change, :heat_phase, :cumulative, :outward, 1)
    check_manifest(
        advance!(advance!(complete(; electron_thermal_bath = (outward, BATH)))),
        "disagrees with its face law" => both(raise),
    )
    # A prescribed heat flux contributes no gas-bath entropy, even if it changes sign.
    check_manifest(
        advance!(divided(PLANE, WARM; electron_thermal_bath = (FLUX, nothing))),
        "joint entropy requires heat exchange" =>
            heat(raise, :boundary_heat, :ideal_joint_entropy) ∘
            phase(raise, :heat_phase, :cumulative, :ideal_joint_entropy),
    )
    # Reverse the stored heat at one Robin face while keeping its rounding identity intact.
    hot = (coefficient = 0.001, temperature = 100.0)
    cold = (coefficient = 0.001, temperature = 0.001)
    sim = advance!(divided(PLANE, WARM; electron_thermal_bath = (hot, cold)))
    boundary = mixed_hall_pic_state(sim).report.field.thermal.boundary_heat
    @test iszero(boundary.ideal_removed[1]) && boundary.represented_inward[1] > 0
    @test iszero(boundary.ideal_inward[2]) && boundary.represented_inward[2] < 0
    function reverse_heat(side)
        stored = boundary.represented_inward[side]
        return heat(-, :boundary_heat, :represented_inward, side) ∘
               heat(x -> x - 2stored, :boundary_heat, :storage_defect, side)
    end
    check_manifest(
        sim,
        "disagrees with its face law" => reverse_heat(1),
        "disagrees with its face law" => reverse_heat(2),
    )
end

@testset "Stream replay detects a changed newborn tag" begin
    sim = advance!(complete())
    saved = mixed_hall_pic_state(sim)
    # Species one has namespace zero. Select one physical owner after migration.
    ps = saved.species[1]
    p = findfirst(>=(saved.reservoir_phase.initial_next_index[1]), ps.id)
    owner = MPI.Allreduce(p === nothing ? typemax(Int) : Int(RANK), min, MPI.COMM_WORLD)
    @test owner < typemax(Int)
    message = on_rank(owner, "newborn differs from its trajectory")
    in_directory() do directory
        intact = state(sim)
        manifest = save_mpi_checkpoint(directory, sim)
        RANK == owner && (ps.tag[p] ⊻= UInt32(1))
        held = state(sim)
        @test_throws message save_mpi_checkpoint(directory, sim)
        @test isempty(differences(state(sim), held))
        load_mpi_checkpoint!(sim, directory)
        @test isempty(differences(state(sim), intact))

        # Recompute both checksums so only the trajectory can detect the changed file.
        if RANK == owner
            record = saved_manifest(manifest)
            file = joinpath(directory, record.generation, record.rank_files[RANK+1])
            change = put(x -> x ⊻ UInt32(1), :species, 1, :tag, p)
            TestSupport._damage_file!(change, file, manifest, true)
        end
        MPI.Barrier(MPI.COMM_WORLD)
        @test_throws message load_mpi_checkpoint!(sim, directory)
        @test isempty(differences(state(sim), intact))
    end
end

@testset "A run moves to one rank and back" begin
    # The model of one rank holds all nodes and all ions.
    function check_equal(sim, alone)
        mine, whole = map(mixed_hall_pic_state, (sim, alone))
        arrays(field) = field isa Tuple ? map(parent, field) : parent(field)
        given = (; fields = map(arrays, whole.fields))
        @test all(<=(1e-13), errors(sim, given, whole.species))
        numbers(state) = map(
            name -> getfield(state, name),
            (:time, :step, :totals, :report, :reservoir_phase, :heat_phase, :thermostat_cumulative),
        )
        @test gap(numbers(whole) => numbers(mine)) <= 1e-12
    end
    sim, alone = advance!(complete()), complete(; comm = MPI.COMM_SELF)
    in_directory() do directory
        save_mpi_checkpoint(directory, sim)
        @test_throws "differs from the destination" load_mpi_checkpoint!(alone, directory)
        load_mpi_checkpoint!(alone, directory; repartition = true)
        check_equal(advance!(sim), advance!(alone))
        path = joinpath(directory, "alone")
        RANK == 0 && save_mpi_checkpoint(path, alone)
        MPI.Barrier(MPI.COMM_WORLD)
        again = load_mpi_checkpoint!(complete(), path; repartition = true)
        check_equal(advance!(again), advance!(alone))
    end
end
