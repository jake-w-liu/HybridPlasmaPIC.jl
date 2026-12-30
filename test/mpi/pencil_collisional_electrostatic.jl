# Charged particles that collide and move in their electrostatic field, divided between 4 ranks.
# This file also tests the parts that all collisional models share: the random numbers, the
# intervals, the clock and the generators of the ranks.
using HybridPlasmaPIC, Test, Main.TestSupport
include("../support/pencil_fields.jl")
include("../support/pencil_particles.jl")
include("../support/pencil_collisions.jl")
include("../support/pencil_collision_channels.jl")
include("../models/support/saved_states.jl")
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const CARRIED, SYMMETRIC = :field_then_coulomb, :coulomb_verlet_coulomb
const RESEED = :sha256_destination_rank_reseed_v1

electrostatic(species; grid = pencils(), options...) =
    distributed_electrostatic_pic(grid, species; grid_dc = :project, options...)
wrap(field, species; options...) =
    distributed_collisional_electrostatic_pic(field, species; COULOMB..., options...)
colliding(species; grid = pencils(), shape = CIC(), options...) =
    wrap(electrostatic(species; grid, shape), species; options...)
start!(model) = init!(model, model.species)
advance!(model, dt = CAP) = step!(model, model.species, dt)
clock(model) = (model.source_time, model.source_count, model.source_elapsed)
state(model) = contents(
    (model.inner.E, model.inner.rho, model.species, model.rng, model.busy[]),
    (model.inner.time[], model.inner.step[], model.inner.last_dt[], model.inner.primed[]),
    (clock(model), model.collision_epoch, model.source_last_dt, model.last_work),
)

errors(model, serial, species) = (
    field_error(serial.E, model.inner.E),
    field_error((serial.n0 .- serial.ne,), (model.inner.rho,)),
    particle_error(model.species, species),
)
small(errors) = all(<=(1024eps()), errors)

"""
    advance_serial!(serial, species, dt, epoch, step; split_policy, options...)

Repeat a step of the ranks with the serial model. For a symmetric step, return the energy and the
momentum at the start and after each of its three parts.
"""
function advance_serial!(serial, species, dt, epoch, step; split_policy = CARRIED, options...)
    scatter!(dt, solver, count) = collide!(species, dt, (solver, epoch, count); options...)
    if split_policy === CARRIED
        step_espic!(serial, species, dt)
        scatter!(dt, 1, step)
        return nothing
    end
    budgets = Vector{Float64}[]
    function record!()
        d = electrostatic_diagnostics(serial, species)
        push!(budgets, [d.total, d.momentum...])
    end
    init_espic!(serial, species) # The velocities belong to the time of the field.
    record!()
    scatter!(dt / 2, 4, 2step - 2)
    record!()
    step_espic!(serial, species, dt)
    for ps in species # This step leaves the velocities in the middle. The new field finishes it.
        E = gather_vector!(similar.(ps.v), serial.E, ps, CELLS, serial.shape)
        foreach((v, E) -> v .+= ps.q / ps.m * dt / 2 .* E, ps.v, E)
    end
    record!()
    scatter!(dt / 2, 4, 2step - 1)
    return record!()
end

# The first grid belongs to the run, and the other one to the ranks that take it over. The number
# at the end identifies the format of the files in the guide. Run `n` starts n times, and each
# start uses new random numbers.
const WIDE, SLICES, ROWS = (2, 2), (1, 4), (4, 1)
const RUNS = (
    (CIC(), WIDE, SLICES, (; coulomb_log = [1.0 0.6; 0.6 0.0], collision_stream = SHA), 2),
    (TSC(), ROWS, WIDE, (; step_policy = :variable), 6),
    (
        PCS(),
        SLICES,
        ROWS,
        (; split_policy = SYMMETRIC, step_policy = :variable, collision_stream = SHA),
        20,
    ),
    (CIC(), WIDE, ROWS, (; split_policy = SYMMETRIC, angle_law = :exact_mean), 21),
    (CIC(), WIDE, SLICES, (; split_policy = SYMMETRIC, coulomb_log = zeros(2, 2)), 21),
)
@testset "Four ranks repeat run $run" for run in eachindex(RUNS)
    shape, process_grid, other, options, schema = RUNS[run]
    epoch, variable = run - 1, haskey(options, :step_policy)
    species = plasma()
    serial = init_espic!(ElectrostaticPIC(CELLS, species; shape), species)
    model = colliding(share(species); grid = pencils(; process_grid), shape, options...)
    foreach(_ -> @test(start!(model) === model), 0:epoch)
    follow!(dt, step) = advance_serial!(serial, species, dt, epoch, step; options...)
    # A variable clock rounds the exact sum of its intervals. A fixed one adds step by step.
    intervals = variable ? (CAP, 0.02, CAP) : (CAP, CAP, CAP)
    exact = variable ? sum(Q, intervals) : Q(0)
    budgets = nothing
    for step = 1:2
        budgets = follow!(intervals[step], step)
        @test advance!(model, intervals[step]) === model
        @test small(errors(model, serial, species))
    end

    d = electrostatic_diagnostics(model, model.species)
    known = electrostatic_diagnostics(serial, species)
    @test (d.time, d.step) == (d.source_time, d.source_count) == (sum(intervals[1:2]), 2)
    @test all(name -> ≈(d[name], known[name]; rtol = 1024eps()), (:kinetic, :field, :total))
    policy = get(options, :collision_stream, PHILOX)
    @test d.collision_stream == (; policy, seed = SEED, epoch)
    @test d.split_policy == get(options, :split_policy, CARRIED)
    if variable
        @test d.exact_source_time == exact - Q(CAP)
        @test d.collision_last_duration == intervals[2]
    end
    if budgets !== nothing
        flat(part) = [part.energy, part.momentum...]
        (; before, after, work) = d.last_work
        @test flat(after) == flat(before) + sum(flat, work)
        expected = [budgets[1], diff(budgets)...]
        @test reduce(hcat, flat.((before, work...))) ≈ reduce(hcat, expected) rtol = 1024eps()
        @test (d.velocity_phase, d.collision_last_duration) == (:synchronous_integer, intervals[2])
    end

    # Ranks with other cells take over the run from its files, and from the model itself.
    grid = pencils(; process_grid = other)
    loaded, moved = [colliding(without_particles(species); grid, shape, options...) for _ = 1:2]
    in_directory() do directory
        @test saved_manifest(save_mpi_checkpoint(directory, model)).schema == schema
        @test load_mpi_checkpoint!(loaded, directory; repartition = true) === loaded
    end
    @test repartition_espic!(moved, model) === moved
    follow!(CAP, 3)
    for next in (loaded, moved)
        advance!(next)
        @test small(errors(next, serial, species))
        @test clock(next) == (variable ? Float64(exact) : sum(intervals), 3, exact)
    end
    if variable
        via_two_ranks!(model, moved, species) do grid
            colliding(without_particles(species); grid, shape, options...)
        end
        @test small(errors(moved, serial, species))
        @test clock(moved) == (Float64(exact), 3, exact)
        message = "exact time differs from its public clock"
        check_publication(message, repartition_espic!, moved, model) do source
            source.source_elapsed += 1
        end
    end
end

fresh(; options...) = start!(colliding(share(plasma()); options...))
started(; options...) = advance!(fresh(; options...))
target(; options...) = colliding(without_particles(plasma()); options...)
const OWN = (; collision_seed = nothing, rng = Xoshiro(RANK))

@testset "Variable electrostatic collisions round the exact sum of the intervals" begin
    check_cumulative_clock(electrostatic_diagnostics, repartition_espic!)
end

@testset "Six three-species channels keep their pairs and continue on four ranks" begin
    in_directory() do directory
        on_two_ranks(comm -> channel_save(comm, directory))
        pencil_channels(MPI.COMM_WORLD, directory)
    end
end

@testset "Each rank can draw from a generator of its own" begin
    model, idle = fresh(; OWN...), fresh(; OWN..., coulomb_log = zeros(2, 2))
    others, rng = share(plasma()), Xoshiro(RANK)
    plain = init_espic!(electrostatic(others), others)
    expected() = contents(plain.E, others, rng)
    for step = 1:2
        step_espic!(plain, others, CAP)
        if step == 1 # Without collisions, no number is drawn.
            advance!(idle)
            present = contents(idle.inner.E, idle.species, idle.rng)
            @test isempty(differences(present, expected()))
        end
        # A rank visits its cells in the same order as the serial operator.
        collide_coulomb!(others, CELLS, CAP; coulomb_log = LOGARITHMS, RATES..., rng)
        rand(model.candidate_rng) # This repeats what a refused step leaves behind.
        advance!(model)
        present = contents(model.inner.E, model.species, model.rng)
        @test isempty(differences(present, expected()))
    end

    # On the same pencils, each rank keeps its generator. On others, it needs a new one.
    @test repartition_espic!(target(; OWN...), model).rng == rng
    message = on_rank(1, "nonzero recurrence state")
    check_publication(message, repartition_espic!, target(; OWN...), model) do source
        RANK == 1 && copy!(source.rng, Xoshiro(0, 0, 0, 0))
    end
    grid = pencils(; process_grid = SLICES)
    reseeded() = target(; OWN..., grid)
    moved = [repartition_espic!(reseeded(), model; rng_redistribution = RESEED) for _ = 1:2]
    @test moved[1].rng == moved[2].rng
    @test allunique(MPI.Allgather(moved[1].rng.s0, MPI.COMM_WORLD))
    in_directory() do directory
        record, key = saved_manifest(save_mpi_checkpoint(directory, model)), IOBuffer()
        @test record.schema == 1
        options = (; rng_redistribution = RESEED)
        loaded = load_mpi_checkpoint!(reseeded(), directory; repartition = true, options...)
        # The guide on the random numbers describes this seed.
        name = "pencil_collisional_electrostatic_manifest"
        for text in ("HybridPlasmaPIC rank stream redistribution v1", name, record.generation)
            write(key, text, 0x00)
        end
        foreach(digest -> write(key, hex2bytes(digest)), record.rank_sha256)
        write(key, hton.(UInt64[4, 4, RANK]))
        seed = foldl((a, b) -> a << 8 | b, sha256(take!(key))[1:16]; init = UInt128(0))
        @test loaded.rng == Xoshiro(seed)
        check_inputs(
            "applies only with repartition=true" =>
                () -> load_mpi_checkpoint!(target(; OWN...), directory; options...),
            "requires rng_redistribution=:sha256" =>
                () -> load_mpi_checkpoint!(reseeded(), directory; repartition = true),
        )
    end
    check_inputs(
        "must be nothing or :sha256" =>
            () -> repartition_espic!(reseeded(), model; rng_redistribution = :copy),
        "requires rng_redistribution=:sha256" => () -> repartition_espic!(reseeded(), model),
        "matching rank or global streams" => () -> repartition_espic!(target(; grid), model),
    )

    # The files of two ranks hold only two generators.
    in_directory() do directory
        on_two_ranks() do comm
            pair = colliding(share(plasma(), 2); grid = pencils(; comm), OWN...)
            save_mpi_checkpoint(directory, start!(pair))
        end
        options = (; repartition = true, rng_redistribution = RESEED)
        loaded = load_mpi_checkpoint!(target(; OWN...), directory; options...)
        @test allunique(MPI.Allgather(loaded.rng.s0, MPI.COMM_WORLD))
    end
end

merged(; changes...) = record -> merge(record, changes)

@testset "Fixed Coulomb clocks replay the accepted steps with rank generators" begin
    message = "time differs from its source count"
    check_fixed_clock(electrostatic_diagnostics, repartition_espic!, message, OWN)
    symmetric = started(; split_policy = SYMMETRIC)
    symmetric.source_time = nextfloat(CAP)
    @test_throws "clock differs from its step count" advance!(symmetric)
end

@testset "The ranks continue a run from their files" begin
    check_restart(
        () -> fresh(; OWN...),
        advance!;
        refused = [
            on_rank(1, "RNG algorithm differs") => put(MersenneTwister(1), :rng),
            on_rank(1, "nonzero recurrence state") => put(Xoshiro(0, 0, 0, 0), :rng),
        ],
        refused_manifests = [
            "source ledger differs" => merged(; source_time = 0.2),
            "fixed interval differs" => merged(; last_dt = 0.05),
        ],
    )
    unstepped = (source_count = 0, source_time = 0.0, source_elapsed = Q(0), source_last_dt = 0.0)
    colder(part) = put(energy -> energy - 1000, :last_work, part, :energy)
    shift(part, amount) = put(x -> x + amount, :last_work, :work, part, :momentum, 1)
    third = Q(1) / 3
    # The two changes cancel in the sum of all three stages.
    impossible = shift(:opening_collision, third) ∘ shift(:closing_collision, -third)
    message = "work requires power-of-two denominators"
    check_restart(
        () -> fresh(; split_policy = SYMMETRIC, step_policy = :variable),
        model -> advance!(model, 0.07);
        refused = [
            on_rank(1, "rank phase differs from the manifest") => put(raise, :source_count),
            on_rank(1, "u_floor does not match the model") => put(raise, :u_floor),
            "differs from its exact work receipt" => put(raise, :inner, :species, 1, :v, 1, 1),
        ],
        refused_manifests = [
            "requires a UInt64 epoch" => merged(; collision_epoch = 0),
            "typed clock of a completed source" => merged(; phase = :uninitialized),
            "an unadvanced field holder" =>
                merged(; primed = true, last_dt = 0.07, time = 0.07, step = 1),
            "must use finite grid precision" => merged(; source_last_dt = Inf),
            "requires zero clock and interval" => merged(; source_count = 0),
            "must include its last interval" => merged(; source_last_dt = 0.08),
            "half steps are not resolved" => merged(; source_last_dt = 1e-308),
            "differs from its public clock" => put(raise, :source_elapsed),
            "outside its resolved cap" =>
                merged(; source_last_dt = 0.2, source_time = 0.2, source_elapsed = Q(0.2)),
            "exact interval or source count differs" => merged(; source_count = 2),
            "cannot carry work" => merged(; unstepped...),
            "requires exact accepted work" => merged(; last_work = nothing),
            "exact scalar must be finite" => put(big(1) // 0, :last_work, :after, :energy),
            message => impossible,
            "does not close its exact budgets" => put(raise, :last_work, :work, :verlet, :energy),
            "does not close its exact budgets" => colder(:before) ∘ colder(:after),
        ],
    )
    model = started(; split_policy = SYMMETRIC)
    model.last_work = impossible((last_work = model.last_work,)).last_work
    @test_throws message advance!(model, 0)
    idle = started(; split_policy = SYMMETRIC, coulomb_log = zeros(2, 2))
    opposite = shift(:opening_collision, 1) ∘ shift(:closing_collision, -1)
    check_manifest(idle, "inactive collisional ES cannot record collision work" => opposite)
    # This shift leaves the public clock unchanged, but makes the only
    # earlier request fall between two consecutive Float64 values.
    clock_error = "exact interval or source count differs"
    for split in (SYMMETRIC, CARRIED)
        variable = fresh(; split_policy = split, step_policy = :variable)
        advance!(advance!(variable, 1 / 16), 1 / 32)
        diagnostic = electrostatic_diagnostics(variable, variable.species)
        @test diagnostic.exact_source_time == 3 // 32
        shifted = put(t -> t + Q(2.0^-80), :source_elapsed)
        check_manifest(variable, clock_error => shifted)
        variable.source_elapsed += Q(2.0^-80)
        held = state(variable)
        @test_throws clock_error electrostatic_diagnostics(variable, variable.species)
        @test_throws clock_error advance!(variable, 0)
        @test_throws clock_error advance!(variable)
        @test isempty(differences(state(variable), held))
    end
    check_manifest(
        started(; split_policy = SYMMETRIC),
        "last interval differs from fixed dt" => merged(; source_last_dt = 0.05),
        "clock differs from its step count" => merged(; source_time = 0.15),
    )
    check_manifest(
        started(),
        "time differs from its source count" => merged(; time = 0.15, source_time = 0.15),
        "source step must lie in" => merged(; step = 2^32, source_count = 2^32),
    )
end

@testset "Every rank learns of an argument that one rank refuses" begin
    mine = share(plasma())
    build(; options...) = colliding(mine; options...)
    positive = "must be finite and positive"
    advanced = step_espic!(init_espic!(electrostatic(mine), mine), mine, CAP)
    limit = EXT._pencil_collision_stream_policy
    check_inputs(
        on_rank(1, "dt $positive") => () -> build(; dt = faulty(0, CAP)),
        on_rank(1, "before conversion") => () -> build(; dt = short_interval()),
        on_rank(1, "half steps are not resolved") => () -> build(; dt = faulty(1e-308, CAP)),
        on_rank(1, "must be :fixed or :variable") =>
            () -> build(; step_policy = faulty(:free, :fixed)),
        on_rank(1, "epsilon0 $positive") => () -> build(; epsilon0 = faulty(-1, 1 / 2)),
        on_rank(1, "weight_to_number $positive") =>
            () -> build(; weight_to_number = faulty(0, 1 / 2)),
        on_rank(1, "must resolve equally") => () -> build(; epsilon0 = faulty(1, 1 / 2)),
        on_rank(1, "u_floor $positive") => () -> build(; u_floor = faulty(0, 1e-2)),
        on_rank(1, "angle_law must be") => () -> build(; angle_law = faulty(:nanbu, :takizuka_abe)),
        on_rank(1, "must be symmetric") =>
            () -> build(; coulomb_log = faulty([1 2; 3 1], LOGARITHMS)),
        on_rank(1, "a stock rng or collision_seed") =>
            () -> build(; collision_seed = faulty(nothing, SEED)),
        on_rank(1, "choose only one") => () -> build(; rng = faulty(Xoshiro(1), nothing)),
        on_rank(1, "in the UInt64 range") => () -> build(; collision_seed = faulty(-1, SEED)),
        on_rank(1, "in the UInt64 range") => () -> build(; collision_seed = faulty(true, SEED)),
        on_rank(1, "in the UInt64 range") => () -> build(; collision_seed = faulty(1.0, SEED)),
        on_rank(1, "in the UInt64 range") =>
            () -> build(; collision_seed = faulty(big(2)^64, SEED)),
        on_rank(1, "nonzero recurrence state") =>
            () -> build(; OWN..., rng = faulty(Xoshiro(0, 0, 0, 0), Xoshiro(1))),
        on_rank(1, "unknown distributed collisional ES split policy") =>
            () -> build(; split_policy = faulty(:lie, CARRIED)),
        on_rank(1, "symmetric distributed collisional ES requires collision_seed") =>
            () -> build(; OWN..., split_policy = faulty(SYMMETRIC, CARRIED)),
        on_rank(1, "unknown global collision stream policy") =>
            () -> build(; collision_stream = faulty(:philox, SHA)),
        on_rank(1, "collision_stream requires collision_seed") =>
            () -> build(; OWN..., collision_stream = faulty(SHA, nothing)),
        on_rank(1, "configuration differs") => () -> build(; u_floor = faulty(1e-3, 1e-2)),
        on_rank(1, "configuration differs") =>
            () -> build(; angle_law = faulty(:exact_mean, :takizuka_abe)),
        on_rank(1, "configuration differs") =>
            () -> build(; OWN..., rng = faulty(MersenneTwister(1), Xoshiro(1))),
        "before inner stepping" => () -> wrap(advanced, mine),
        "zero background and neutrality=:require" =>
            () -> wrap(electrostatic(mine; neutrality = :neutralize), mine),
        "zero background and neutrality=:require" =>
            () -> wrap(electrostatic(mine; background_charge = 1), mine),
        "at most 65535 species" => () -> limit(PHILOX, SEED, CELLS, 65536),
        "global cell count must lie in" => () -> limit(PHILOX, SEED, (; n = (2^12, 2^12, 2^8)), 1),
    )
    @test limit(PHILOX, SEED, (; n = (2^12, 2^12, 2^8 - 1)), 65535) === PHILOX
    @test build(; coulomb_log = 2).coulomb_log === 2.0
    first_dt = BigFloat(2floatmin())
    edge = build(; dt = first_dt)
    @test edge.dt == 2floatmin()
    @test EXT._pencil_collision_step_interval(edge, first_dt, Float64, "ES") == edge.dt

    # The converted interval would be a legal first step on every rank.
    free = fresh(; step_policy = :variable, coulomb_log = 0)
    held = state(free)
    @test_throws on_rank(1, "before conversion") advance!(free, short_interval())
    @test isempty(differences(state(free), held))
    @test advance!(free, first_dt) === free
    @test free.source_count == 1 && free.source_time == 2floatmin()
    seeds = (0, typemax(UInt64))
    @test all(seed -> build(; collision_seed = seed).collision_seed === UInt64(seed), seeds)
end

@testset "A refused call changes nothing on any rank" begin
    model, twin = started(), started()
    free = started(; step_policy = :variable)
    before = state(model)
    check_inputs(
        on_rank(1, "dt must be real") => () -> advance!(model, faulty("1", CAP)),
        on_rank(1, "requires finite dt") => () -> advance!(model, faulty(NaN, CAP)),
        on_rank(1, "requires nonnegative dt") => () -> advance!(model, faulty(-CAP, CAP)),
        on_rank(1, "half steps are not resolved") => () -> advance!(model, faulty(1e-308, CAP)),
        on_rank(1, "nonzero dt must survive") => () -> advance!(model, faulty(big"1e-400", CAP)),
        on_rank(1, "before conversion") => () -> advance!(model, short_interval(model.dt)),
        on_rank(1, "requires its fixed dt") => () -> advance!(model, faulty(0.05, CAP)),
        on_rank(1, "interval exceeds its dt cap") => () -> advance!(free, faulty(0.11, CAP)),
        on_rank(1, "configuration differs") => () -> advance!(free, faulty(0.05, CAP)),
        "particle sets and q/m are fixed" => () -> init!(model, share(plasma())),
    )
    @test advance!(model, 0) === model
    @test isempty(differences(state(model), before))
    @test isempty(differences(state(advance!(model)), state(advance!(twin))))

    # Two electrons with the same number rest in the center of a cell.
    function twins!(ps)
        for (x, v, dx) in zip(ps.x, ps.v, CELLS.dx)
            x[2:3] .= (floor(x[2] / dx) + 1 / 2) * dx
            v[2:3] .= 0
        end
        ps.id[3] = ps.id[2]
    end
    function heavier!(model)
        foreach(ps -> (ps.q *= 2; ps.m *= 2), model.species)
        poisson_E!(model.inner)
    end
    function share_velocity!(model)
        RANK == 1 || return
        ps = model.species[1]
        scratch = model.workspace.populations[1].velocity
        foreach(copyto!, scratch, ps.v)
        ps.v = scratch
    end
    function late!(model, time, count)
        model.inner.time[] = model.source_time = time
        model.inner.step[] = model.source_count = count
        model.source_elapsed = Q(time)
    end
    advance_inner!(model) = step_espic!(model.inner, model.species, CAP)
    store(model) = in_directory(directory -> save_mpi_checkpoint(directory, model))
    symmetric(; options...) = started(; split_policy = SYMMETRIC, options...)
    raw() = colliding(share(plasma()))
    push_one!(model) = RANK == 1 && (model.species[1].v[1][1] += 1)
    initialize_inner!(model) = init_espic!(model.inner, model.species)
    for (message, operation, build, damage!) in (
        ("initialize distributed collisional ES", advance!, raw, initialize_inner!),
        (on_rank(1, "concurrent or reentrant"), advance!, started, m -> m.busy[] = RANK == 1),
        (
            on_rank(1, "Coulomb logarithms are fixed"),
            advance!,
            started,
            m -> RANK == 1 && (m.coulomb_log[1, 2] = 1),
        ),
        ("particle sets and q/m are fixed", advance!, started, heavier!),
        (on_rank(1, "workspace must not alias particles"), advance!, started, share_velocity!),
        (
            on_rank(1, "workspace cell buffers have wrong lengths"),
            advance!,
            started,
            m -> RANK == 1 && push!(m.workspace.populations[1].offset, 0),
        ),
        ("source ledger differs from its inner clock", advance!, started, advance_inner!),
        ("requires an unadvanced field holder", advance!, symmetric, advance_inner!),
        ("opening budget differs", advance!, symmetric, push_one!),
        ("differs from its exact work receipt", store, symmetric, push_one!),
        (
            on_rank(1, "distinct particle IDs"),
            advance!,
            started,
            m -> RANK == 1 && twins!(m.species[1]),
        ),
        (
            "time must advance",
            advance!,
            () -> started(; step_policy = :variable),
            m -> late!(m, 2.0^60, 1),
        ),
        ("source step must lie in", advance!, started, m -> late!(m, CAP, Int(typemax(UInt32)))),
        (
            "symmetric closing source step must lie in",
            advance!,
            symmetric,
            m -> m.source_count = 2^31,
        ),
    )
        damaged = build()
        damage!(damaged)
        held = state(damaged)
        @test_throws message operation(damaged)
        @test isempty(differences(state(damaged), held))
    end
end

@testset "A model moves only to one with the same collisions" begin
    source, grid = started(), pencils(; process_grid = SLICES)
    receiver = target(; grid)
    before = state(receiver)
    reversed = MPI.Comm_split(MPI.COMM_WORLD, 0, -RANK) # The ranks in reverse order.
    check_inputs(
        "identical or congruent communicators" =>
            () -> repartition_espic!(target(; grid = pencils(; comm = reversed)), source),
        "u_floor does not match the model" =>
            () -> repartition_espic!(target(; grid, u_floor = 1e-3), source),
        "angle_law does not match the model" =>
            () -> repartition_espic!(target(; grid, angle_law = :exact_mean), source),
        "takes no rng_redistribution" =>
            () -> repartition_espic!(receiver, source; rng_redistribution = RESEED),
    )
    @test isempty(differences(state(receiver), before))
end
