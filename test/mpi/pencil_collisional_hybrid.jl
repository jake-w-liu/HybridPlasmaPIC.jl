# Kinetic ions that collide and move with fluid electrons, divided between 4 ranks. The file on
# the electrostatic model also tests what all collisional models share.
using HybridPlasmaPIC, Test, Main.TestSupport
include("../support/pencil_fields.jl")
include("../support/pencil_particles.jl")
include("../support/pencil_hybrid.jl")
include("../support/pencil_collisions.jl")
include("../models/support/saved_states.jl")
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const CARRIED, SYNCHRONOUS = :field_then_coulomb, :coulomb_field_coulomb
const DIRECT = :coulomb_boris_coulomb
const JOINED = :coulomb_joined_boris_coulomb
const ISOTHERMAL, RESISTIVE = IsothermalElectrons(0.3), TransportElectrons(7 / 5)
const FLOOR = 0.05 # No cell has a smaller density.

# Most cells hold two protons and two alpha particles.
crowd() = ions(; per_cell = 2, alphas = 240)
wrap(hybrid, species; options...) =
    distributed_collisional_hybrid(hybrid, species; COULOMB..., options...)
colliding(species, closure = ISOTHERMAL; grid = pencils(), physics = (;), options...) =
    wrap(divided(species, closure; grid, nfloor = FLOOR, physics...), species; options...)
start!(model) = init!(model, model.species)
advance!(model, dt = CAP) = step!(model, model.species, dt; NB = 3)
fresh(; options...) = start!(colliding(share(crowd()); options...))
started(; options...) = advance!(fresh(; options...))
work(model, species) = H.collisional_hybrid_collision_work(model, species)
fields(model) = EXT._pencil_hybrid_checkpoint_live_fields(model)
state(model) = contents(
    fields(model.inner),
    EXT._pencil_hybrid_saved_clock(model.inner, model),
    model.species,
    model.busy[],
)
small(errors) = all(<=(1024eps()), errors)

# The random numbers of the serial model. It lets the ions of one cell collide after those of
# another, and when it returns to an earlier cell, the next stage of the step has begun.
mutable struct Stages
    numbers::Vector{Any}
    place::NTuple{3,Int}
end
function Base.copy!(a::Stages, b::Stages)
    a.numbers = deepcopy(b.numbers)
    a.place = b.place
    return a
end
H._validate_collisional_rng(::Stages) = nothing
function H._collisional_rng_buffers(stages::Stages)
    # The stage queue changes even for counter streams. The independent
    # reference generator also mutates its key and unread words.
    buffers = AbstractVector[stages.numbers]
    for stream in stages.numbers
        stream isa Documented && push!(buffers, stream.key, stream.unread)
    end
    return Tuple(buffers)
end
function H._coulomb_cell_rng(::Nothing, stages::Stages, cell, a, b)
    (a, b, cell) > stages.place || popfirst!(stages.numbers)
    stages.place = (a, b, cell)
    return H._coulomb_cell_rng(nothing, first(stages.numbers), cell, a, b)
end

@testset "The serial reference can roll back every stage" begin
    for policy in (SHA, PHILOX)
        live = Stages([random_numbers((s, 0, 1), policy) for s in (5, 6)], (0, 0, 0))
        saved = copy!(Stages([], (0, 0, 0)), live)
        @test isnothing(H._validate_collisional_rng_pair(live, saved, "serial reference"))
        @test_throws "independent" H._validate_collisional_rng_pair(
            live,
            Stages(live.numbers, live.place),
            "serial reference",
        )
        if policy === SHA
            shared = Stages(copy(live.numbers), live.place)
            @test_throws "independent" H._validate_collisional_rng_pair(
                live,
                shared,
                "serial reference",
            )
        end
        draw() = rand(H._coulomb_cell_rng(nothing, live, 1, 1, 1), Float64)
        first_pair = (draw(), draw())
        @test length(live.numbers) == 1 && length(saved.numbers) == 2
        copy!(live, saved)
        @test (draw(), draw()) == first_pair
    end
end

"Return the serial model for `colliding`."
function undivided(
    species,
    closure;
    shape = CIC(),
    η = 0,
    split = CARRIED,
    coulomb_log = LOGARITHMS,
    angle_law = :takizuka_abe,
    _...,
)
    hybrid = HybridStepper(CELLS, HybridModel(closure; nfloor = FLOOR, η), shape, 0)
    foreach(copyto!, hybrid.fields.B, FIELD)
    foreach(copyto!, pressures(hybrid, closure), PRESSURE)
    options = (; RATES..., coulomb_log, angle_law, split, dt = CAP, variable_intervals = true)
    serial = CollisionalHybridStepper(hybrid, species; options..., rng = Stages([], (0, 0, 0)))
    return init!(serial, species)
end

# The first grid belongs to the run, and the other one to the ranks that take it over. The numbers
# at the end identify the format of the files, the collisions and the hybrid model in the guide.
# Run `n` starts n times, and each start uses new random numbers.
const WIDE, SLICES, ROWS = (2, 2), (1, 4), (4, 1)
const RUNS = (
    (
        ISOTHERMAL,
        WIDE,
        SLICES,
        (;),
        (; coulomb_log = [1.0 0.6; 0.6 0.0], collision_stream = SHA),
        (10, 0, 0),
    ),
    (RESISTIVE, ROWS, WIDE, (; η = 0.02, shape = TSC()), (; step_policy = :variable), (10, 5, 6)),
    (
        ISOTHERMAL,
        SLICES,
        ROWS,
        (; shape = PCS()),
        (; split = SYNCHRONOUS, step_policy = :variable, collision_stream = SHA),
        (10, 7, 45),
    ),
    (
        RESISTIVE,
        WIDE,
        ROWS,
        (; η = 0.02),
        (; split = SYNCHRONOUS, angle_law = :exact_mean),
        (10, 8, 4),
    ),
    (
        RESISTIVE,
        SLICES,
        WIDE,
        (; η = 0.02),
        (; split = DIRECT, step_policy = :variable, angle_law = :exact_mean),
        (10, 9, 4),
    ),
    (
        ISOTHERMAL,
        WIDE,
        SLICES,
        (; shape = PCS()),
        (; split = JOINED, step_policy = :variable, collision_stream = SHA),
        (10, 7, 45),
    ),
)
@testset "Four ranks repeat run $run" for run in eachindex(RUNS)
    closure, process_grid, other, physics, options, schemas = RUNS[run]
    epoch, variable, species = run - 1, haskey(options, :step_policy), crowd()
    serial = undivided(species, closure; physics..., options...)
    grid = pencils(; process_grid)
    model = colliding(share(species), closure; grid, physics, options...)
    foreach(_ -> @test(start!(model) === model), 0:epoch)

    policy, split = get(options, :collision_stream, PHILOX), get(options, :split, CARRIED)
    solvers = split === CARRIED ? (3,) : (5, 6)
    intervals = variable ? (CAP, 0.02, CAP) : (CAP, CAP, CAP)
    function follow!(step)
        serial.rng.numbers = [random_numbers((solver, epoch, step), policy) for solver in solvers]
        serial.rng.place = (0, 0, 0)
        step!(serial, species, intervals[step]; NB = 3)
    end
    for step = 1:2
        follow!(step)
        @test advance!(model, intervals[step]) === model
        @test small(errors(model.inner, serial.inner, species))
    end

    d = hybrid_diagnostics(model, model.species)
    @test (d.time, d.step) == (d.source_time, d.source_count) == (sum(intervals[1:2]), 2)
    @test d.kinetic ≈ kinetic_energy(species) rtol = 1024eps()
    @test d.collision_stream == (; policy, seed = SEED, epoch)
    @test d.split_policy == split
    @test haskey(d, :collision_time_before) == variable
    variable && @test (d.collision_time_before, d.collision_last_duration) == intervals[1:2]
    split === CARRIED || @test d.collision_work == work(model, model.species)

    # Ranks with other cells take over the run from its files, and from the model itself.
    target() = colliding(
        without_particles(species),
        closure;
        grid = pencils(; process_grid = other),
        physics,
        options...,
    )
    loaded, moved = target(), target()
    in_directory() do directory
        record = saved_manifest(save_mpi_checkpoint(directory, model))
        names = (:schema, :collision_schema, :composed_schema)
        @test map(name -> get(record, name, 0), names) == schemas
        @test load_mpi_checkpoint!(loaded, directory; repartition = true) === loaded
    end
    @test repartition_hybrid!(moved, model) === moved
    follow!(3)
    for next in (loaded, moved)
        advance!(next)
        @test small(errors(next.inner, serial.inner, species))
        @test (next.source_time, next.source_count) == (sum(intervals), 3)
        split === CARRIED && continue
        mine, known = work(next, next.species), work(serial, species)
        numbers(work) = collect(Base.tail(values(work))) # The first entry names the split.
        @test numbers(mine) ≈ numbers(known) atol = 1024eps() * d.kinetic
    end
    if variable
        via_two_ranks!(model, moved, species) do grid
            colliding(without_particles(species), closure; grid, physics, options...)
        end
        @test small(errors(moved.inner, serial.inner, species))
        @test (moved.source_time_before, moved.source_time) == (sum(intervals[1:2]), sum(intervals))
        message = "interval differs from its clock"
        check_publication(message, repartition_hybrid!, moved, model) do source
            source.source_time_before /= 2
        end
    end
end

# In a step of the hybrid model, the collisions follow the antenna.
@testset "The antenna acts before the ions collide" begin
    antenna, species = (; reservoir = (energy = 1 / 8, polarity = -1), reservoir_power = 1), crowd()
    bare = divided(share(species), ISOTHERMAL; nfloor = FLOOR, antenna)
    step!(init!(bare, bare.owners), bare.owners, CAP; NB = 3)
    model = started(; physics = (; antenna))
    idle = started(; physics = (; antenna), coulomb_log = zeros(2, 2))
    clock(model) = EXT._pencil_hybrid_saved_clock(model)
    known = contents(fields(bare), clock(bare), bare.owners)
    @test isempty(differences(contents(fields(idle.inner), clock(idle.inner), idle.species), known))
    unchanged(model) = contents(model.fields.B, model.fields.n, clock(model))
    @test isempty(differences(unchanged(model.inner), unchanged(bare)))
    collided = together(bare.owners, species)
    collide!(collided, CAP, (3, 0, 1))
    @test particle_error(model.species, collided) <= 1024eps()
end

merged(; changes...) = record -> merge(record, changes)
source(change, path...) = put(change, :collision_source, path...)

@testset "The saved clock and work must fit together" begin
    options = (; split = SYNCHRONOUS, step_policy = :variable)
    check_restart(
        () -> fresh(; options..., physics = (; antenna = (;))),
        model -> advance!(model, 0.07);
        refused_manifests = [
            "antenna opening times differ" => source(raise, :source_time_before),
            "requires exact split work" => source(nothing, :collision_work),
            "must hold two finite exact values" => source(big(1) // 0, :collision_work, 1, 1),
            "first-step work is inconsistent" => source(raise, :collision_work, 1, 1),
        ],
    )
    driven = started(; options..., physics = (; antenna = (;)))
    @test iszero(hybrid_diagnostics(driven, driven.species).collision_time_before)
    driven.source_time_before = nextfloat(0.0)
    @test_throws "antenna opening times differ" advance!(driven, 0)
    check_manifest(
        fresh(; options...),
        "must have zero opening time" => source(0.5, :source_time_before),
        "requires an accepted two-sided step" => source(raise, :collision_work, 1, 1),
    )
    check_manifest(
        started(; options...),
        "opening time is invalid" => source(-1.0, :source_time_before),
        "interval or opening is invalid" => source(0.01, :source_time_before),
        "interval differs from its clock" => merged(; last_dt = 0.05),
    )
    check_manifest(started(), "fixed interval differs" => merged(; last_dt = 0.05))
    check_manifest(
        started(; split = JOINED),
        "integrator_policy does not match" =>
            put(:synchronous_boris_half_kick_native_hybrid_v1, :integrator_policy),
        "collision does not match" =>
            put(:global_cell_coulomb_field_coulomb_synchronized_v2, :collision, :policy),
    )
end

@testset "Live and saved fixed clocks replay each addition" for split in (CARRIED, DIRECT)
    model = fresh(; split)
    foreach(_ -> advance!(model), 1:6)
    @test hybrid_diagnostics(model, model.species).source_time == 0.6
    # Both clocks agree after the edit, and adding the last interval to a
    # different opening could give that time. Six additions of CAP cannot.
    wrong = 6CAP
    @test wrong == nextfloat(0.6)
    message = "time differs from its source count"
    check_manifest(
        model,
        message =>
            record -> begin
                collision_source = merge(record.collision_source, (source_time = wrong,))
                merge(record, (; time = wrong, collision_source))
            end,
    )
    check_publication(message, repartition_hybrid!, fresh(; split), model) do damaged
        damaged.inner.time[] = damaged.source_time = wrong
        held = state(damaged)
        @test_throws message hybrid_diagnostics(damaged, damaged.species)
        @test_throws message advance!(damaged, 0)
        @test_throws message advance!(damaged)
        @test isempty(differences(state(damaged), held))
    end
    model.inner.last_dt[] = CAP / 2
    held = state(model)
    @test_throws "fixed interval differs" advance!(model)
    @test isempty(differences(state(model), held))
end

@testset "The opening clock must fit the earlier variable intervals" begin
    options = (; split = DIRECT, step_policy = :variable)
    model = advance!(started(; options...))
    # Both copies of the closing time still agree with the final addition.
    # After just two steps the opening is exactly the first interval.
    function opening(t)
        return function (record)
            time = t + record.last_dt
            clocks = (source_time_before = t, source_time = time)
            collision_source = merge(record.collision_source, clocks)
            return merge(record, (; time, collision_source))
        end
    end
    message = "opening is outside interval bounds"
    check_manifest(
        model,
        message => opening(nextfloat(CAP)),
        message => opening(floatmin()),
        "power-of-two denominators" => source(big(1) // 3, :collision_work, 3, 2),
        "integrator_policy does not match" =>
            put(:synchronized_coulomb_halves_around_native_hybrid_v2, :integrator_policy),
        "collision does not match" =>
            put(:global_cell_coulomb_field_coulomb_synchronized_v2, :collision, :policy),
    )
    # Even a unanimous receipt must pass the same checks as the saved one.
    receipts = model.collision_work
    model.collision_work = put(Q(1 // 3), 3, 2)(receipts)
    before = state(model)
    @test_throws "power-of-two denominators" work(model, model.species)
    @test_throws "power-of-two denominators" hybrid_diagnostics(model, model.species)
    @test_throws "power-of-two denominators" advance!(model, 0)
    @test isempty(differences(state(model), before))
    model.collision_work = receipts
    # Three additions of CAP round above the exact sum. Allow that rounding
    # on a genuine fourth step, but reject an extra interval in both writers.
    advance!(advance!(model))
    @test Q(model.source_time_before) > 3 * Q(CAP)
    # An extra ulp fits a half-ulp allowance for three rounded additions
    # but exceeds the largest possible opening after four steps.
    advance!(model)
    @test model.source_time_before == 0.4
    check_manifest(model, message => opening(nextfloat(0.4)))
    function extra_interval!(damaged)
        damaged.source_time_before += CAP
        damaged.inner.time[] = damaged.source_time = damaged.source_time_before + CAP
    end
    check_publication(extra_interval!, message, repartition_hybrid!, fresh(; options...), model)
    extra_interval!(model)
    held = state(model)
    @test_throws message work(model, model.species)
    @test_throws message hybrid_diagnostics(model, model.species)
    @test_throws message advance!(model, 0)
    @test_throws message advance!(model)
    @test isempty(differences(state(model), held))
end

@testset "Every rank learns of an argument that one rank refuses" begin
    mine, positive = share(crowd()), "must be finite and positive"
    build(; options...) = colliding(mine; options...)
    advanced = divided(mine, ISOTHERMAL; nfloor = FLOOR)
    step!(init!(advanced, mine), mine, CAP; NB = 3)
    check_inputs(
        "before advancing the inner model" => () -> wrap(advanced, mine),
        on_rank(1, "dt $positive") => () -> build(; dt = faulty(0, CAP)),
        on_rank(1, "before conversion") => () -> build(; dt = short_interval()),
        on_rank(1, "must be :fixed or :variable") =>
            () -> build(; step_policy = faulty(:free, :fixed)),
        on_rank(1, "requires a supported Coulomb split") =>
            () -> build(; split = faulty(:lie, CARRIED)),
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
        on_rank(1, "unknown global collision stream policy") =>
            () -> build(; collision_stream = faulty(:philox, SHA)),
        on_rank(1, "configuration differs") => () -> build(; split = faulty(SYNCHRONOUS, CARRIED)),
    )
end

@testset "A refused call changes nothing on any rank" begin
    model = started()
    before = state(model)
    check_inputs(
        on_rank(1, "before conversion") => () -> advance!(model, short_interval(model.dt)),
        on_rank(1, "requires its fixed dt") => () -> advance!(model, faulty(0.05, CAP)),
        "requires split=:coulomb_field_coulomb" => () -> work(model, model.species),
        "owners or factors changed" => () -> work(model, share(crowd())),
        "particle sets and q/m are fixed" => () -> init!(model, share(crowd())),
    )
    @test advance!(model, 0) === model
    @test isempty(differences(state(model), before))

    start_inner!(m) = init!(m.inner, m.species)
    step_inner!(m) = step!(m.inner, m.species, CAP; NB = 3)
    function late!(m; steps = 0)
        count = Int(typemax(UInt32)) - steps
        m.inner.step[] = m.source_count = count
        m.inner.time[] = m.source_time = H._fixed_step_replayed_time(CAP, count)
    end
    stale!(m) = m.inner.step[] = m.source_count = Int(typemax(UInt32)) - 1
    differ!(m) = m.source_time_before = faulty(CAP / 2, m.source_time_before)
    for (message, damaged, damage!) in (
        ("initialize distributed collisional hybrid", colliding(share(crowd())), start_inner!),
        ("source phase differs from its clock", started(), step_inner!),
        ("source step must lie in", started(), late!),
        ("time differs from its source count", started(), stale!),
        (on_rank(1, "configuration differs"), started(; step_policy = :variable), differ!),
    )
        damage!(damaged)
        held = state(damaged)
        @test_throws message advance!(damaged)
        @test isempty(differences(state(damaged), held))
    end
    last_step = started()
    late!(last_step; steps = 1)
    @test advance!(last_step) === last_step
    @test last_step.source_count == typemax(UInt32)
    @test_throws "source step must lie in" advance!(last_step)

    grid = pencils(; process_grid = SLICES)
    target = colliding(without_particles(crowd()); grid, split = SYNCHRONOUS)
    before = state(target)
    @test_throws "requires matching configuration" repartition_hybrid!(target, model)
    @test isempty(differences(state(target), before))
end
