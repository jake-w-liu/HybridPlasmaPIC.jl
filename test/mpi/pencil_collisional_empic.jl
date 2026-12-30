# Charged particles that collide and move in electromagnetic fields, divided between 4 ranks. The
# file on the electrostatic model also tests what all collisional models share.
using HybridPlasmaPIC, LinearAlgebra, Test, Main.TestSupport
include("../support/pencil_fields.jl")
include("../support/pencil_particles.jl")
include("../support/pencil_collisions.jl")
include("../models/support/saved_states.jl")
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const CARRIED, SYNCHRONOUS = :field_then_coulomb, :coulomb_field_coulomb
const C = 2
# Random numbers contain every wave, also those without a derivative.
const FIELDS = [rand(Xoshiro(k), N...) .- 1 / 2 for k = 1:6]

electromagnetic(species; grid = pencils(), options...) =
    distributed_empic(grid, species; grid_dc = :project, c = C, options...)
wrap(field, species; options...) =
    distributed_collisional_empic(field, species; COULOMB..., options...)
function colliding(species; grid = pencils(), field = (;), options...)
    inner = electromagnetic(species; grid, field...)
    foreach(fill_cells!, FIELDS, (inner.E..., inner.B...))
    return wrap(inner, species; options...)
end
start!(model) = init!(model, model.species)
advance!(model, dt = model.dt) = step!(model, model.species, dt)
clock(model) = (model.source_time, model.source_count, model.source_elapsed)
fields(model) = (model.E..., model.B..., model.J..., model.rho_n, model.rho_np1)
state(model) = contents(
    (fields(model.inner), model.species, model.rng, model.busy[]),
    (model.inner.time[], model.inner.step[], model.inner.last_dt[], model.inner.primed[]),
    (clock(model), model.source_previous_time, model.collision_epoch, model.endpoint_work),
)

errors(model, serial, species) = (
    field_error(serial.E, model.inner.E),
    field_error(serial.B, model.inner.B),
    field_error(serial.J, model.inner.J),
    field_error((serial.rho_n, serial.rho_np1), (model.inner.rho_n, model.inner.rho_np1)),
    particle_error(model.species, species),
)
small(errors) = all(<=(1024eps()), errors)

# Push a particle through constant fields, with the scheme of the model. `h` contains q/m.
function push(v, E, B, h)
    minus, t = v + h / 2 * E, h / 2 * B
    plus = minus + 2 / (1 + dot(t, t)) * cross(minus + cross(minus, t), t)
    return plus + h / 2 * E
end
budget(species) = [kinetic_energy(species), total_momentum(species)...]

"""
    collide_together!(serial, species, dt, lag, stage; mobile, options...)

Let the particles collide when their velocities belong to the time of their positions. The model
stores the velocities and the magnetic field of an earlier time, which `lag` tells. Return the
changes of the energy and momentum at the two times.
"""
function collide_together!(serial, species, dt, lag, stage; mobile = (true, true), options...)
    curl = curl!(similar.(serial.E), serial.E, CELLS)
    B = map((B, curl) -> B - lag * curl, serial.B, curl)
    gathered = map(species) do ps
        map(F -> gather_vector!(similar.(ps.v), F, ps, CELLS, serial.shape), (serial.E, B))
    end
    function shift!(time)
        for (ps, moves, (E, B)) in zip(species, mobile, gathered), p in eachindex(ps.weight)
            place(a) = [a[1][p], a[2][p], a[3][p]]
            moves && setindex!.(ps.v, push(place(ps.v), place(E), place(B), ps.q / ps.m * time), p)
        end
        return budget(species)
    end
    stored = budget(species)
    together = shift!(lag)
    collide!(species, dt, stage; options...)
    collided = budget(species)
    return [(collided - together) (shift!(-lag) - stored)]
end

"""
    advance_serial!(serial, species, dt, lag, epoch, step; split_policy, options...)

Repeat a step of the ranks with the serial model. `lag` holds the times by which the velocities
lag behind the positions before and after the step. Return the changes of the energy and momentum
by the collisions before and after the motion.
"""
function advance_serial!(serial, species, dt, lag, epoch, step; split_policy = CARRIED, options...)
    if split_policy === CARRIED
        step_empic!(serial, species, dt)
        before = budget(species)
        collide!(species, dt, (2, epoch, step); options...)
        return zeros(4, 2), [zeros(4) (budget(species) - before)]
    end
    half!(lag, solver) =
        collide_together!(serial, species, dt / 2, lag, (solver, epoch, step); options...)
    opening = half!(lag[1], 7)
    step_empic!(serial, species, dt)
    return opening, half!(lag[2], 8)
end

flat(half) = reduce(hcat, [[part.energy, part.momentum...] for part in values(half)])

# `changes` holds the results of `advance_serial!` for all steps.
function check_work((; opening, closing, previous, cumulative), changes, energy)
    expected = (last(changes)..., sum(sum, changes))
    for (half, known) in zip((opening, closing, cumulative), expected)
        @test flat(half) ≈ known atol = 1024eps() * energy
    end
    @test flat(cumulative) == flat(previous) + flat(opening) + flat(closing)
end

# The first grid belongs to the run, and the other one to the ranks that take it over. The number
# at the end identifies the format of the files in the guide. The fields take `n_sub` steps for
# each step of the collisions. In the last run, only the electrons move.
const WIDE, SLICES, ROWS = (2, 2), (1, 4), (4, 1)
const LONG = 3 / 16 # A third of it is a binary number, too.
const RUNS = (
    ((; n_sub = 3), WIDE, SLICES, (; dt = LONG, collision_stream = SHA), 66),
    ((; shape = TSC(), n_sub = 2), ROWS, WIDE, (; step_policy = :variable), 70),
    ((; shape = PCS()), SLICES, ROWS, (; split_policy = SYNCHRONOUS, collision_stream = SHA), 18),
    (
        (; n_sub = 3, mobile = [true, false]),
        WIDE,
        ROWS,
        (;
            split_policy = SYNCHRONOUS,
            step_policy = :variable,
            dt = LONG,
            coulomb_log = [1.0 0.0; 0.0 0.0],
            angle_law = :exact_mean,
        ),
        118,
    ),
)
@testset "Four ranks repeat run $run" for run in eachindex(RUNS)
    field, process_grid, other, options, schema = RUNS[run]
    epoch, variable, n_sub = run - 1, haskey(options, :step_policy), get(field, :n_sub, 1)
    species, mobile = plasma(), get(field, :mobile, [true, true])
    foreach((ps, moves) -> moves || foreach(v -> fill!(v, 0), ps.v), species, mobile)
    serial = EMPIC(CELLS, species; c = C, field...)
    foreach(copyto!, (serial.E..., serial.B...), FIELDS)
    init_empic!(serial, species)
    model = colliding(share(species); grid = pencils(; process_grid), field, options...)
    foreach(_ -> @test(start!(model) === model), 0:epoch)

    cap = get(options, :dt, CAP)
    intervals = variable ? (cap, cap / 2, cap) : (cap, cap, cap)
    lags = (0, (intervals ./ 2n_sub)...)
    follow!(step) = advance_serial!(
        serial,
        species,
        intervals[step],
        lags[step:step+1],
        epoch,
        step;
        mobile,
        options...,
    )
    changes = [follow!(1)]
    @test advance!(model, intervals[1]) === model
    @test small(errors(model, serial, species))
    push!(changes, follow!(2))
    advance!(model, intervals[2])
    @test small(errors(model, serial, species))

    d = electromagnetic_diagnostics(model, model.species)
    known = electromagnetic_diagnostics(serial, species)
    now(steps) = foldl(+, [dt / n_sub for dt in intervals[1:steps] for _ = 1:n_sub])
    elapsed(steps) = variable ? sum(Q, intervals[1:steps]) : Q(0)
    @test (d.time, d.step) == (d.source_time, d.source_count) == (now(2), 2)
    @test all(name -> ≈(d[name], known[name]; rtol = 1024eps()), (:kinetic, :field, :total))
    policy = get(options, :collision_stream, PHILOX)
    @test d.collision_stream == (; policy, seed = SEED, epoch)
    split = get(options, :split_policy, CARRIED)
    @test d.split_policy == split
    n_sub > 1 && @test d.exact_source_time == sum(Q, intervals[1:2])

    check_work(model.endpoint_work, changes, kinetic_energy(species))
    (; opening, closing, cumulative) = model.endpoint_work
    velocities, work =
        split === SYNCHRONOUS ? (:integer_endpoint, (; opening, closing, cumulative)) :
        (:carried_fast_half, (closing = closing.carried, cumulative = cumulative.carried))
    @test d.collision_velocity_policy == velocities
    @test d.collision_work == work
    @test d.collision_last_duration == intervals[2]

    # Ranks with other cells take over the run from its files, and from the model itself.
    grid = pencils(; process_grid = other)
    loaded, moved = [colliding(without_particles(species); grid, field, options...) for _ = 1:2]
    in_directory() do directory
        @test saved_manifest(save_mpi_checkpoint(directory, model)).schema == schema
        @test load_mpi_checkpoint!(loaded, directory; repartition = true) === loaded
    end
    @test repartition_empic!(moved, model) === moved
    push!(changes, follow!(3))
    for next in (loaded, moved)
        advance!(next)
        @test small(errors(next, serial, species))
        @test clock(next) == (now(3), 3, elapsed(3))
        check_work(next.endpoint_work, changes, kinetic_energy(species))
    end
    if variable && n_sub > 1
        via_two_ranks!(model, moved, species) do grid
            colliding(without_particles(species); grid, field, options...)
        end
        @test small(errors(moved, serial, species))
        @test clock(moved) == (now(3), 3, elapsed(3))
        check_work(moved.endpoint_work, changes, kinetic_energy(species))
        message = "latest fast clock does not replay"
        check_publication(message, repartition_empic!, moved, model) do source
            source.source_previous_time /= 2
        end
    end
end

fresh(; options...) = start!(colliding(share(plasma()); options...))
started(; options...) = advance!(fresh(; options...))
target(; options...) = colliding(without_particles(plasma()); options...)
# Each rank has its own generator, and the intervals can differ.
const OWN = (; collision_seed = nothing, rng = MersenneTwister(RANK), step_policy = :variable)

@testset "Variable electromagnetic collisions round the exact sum for one fast step" begin
    check_cumulative_clock(electromagnetic_diagnostics, repartition_empic!)
end

@testset "Each rank can draw from a generator of its own" begin
    model, others, rng = fresh(; OWN...), share(plasma()), MersenneTwister(RANK)
    plain = electromagnetic(others)
    foreach(fill_cells!, FIELDS, (plain.E..., plain.B...))
    init_empic!(plain, others)
    for dt in (CAP, 0.02)
        step_empic!(plain, others, dt)
        # A rank visits its cells in the same order as the serial operator.
        collide_coulomb!(others, CELLS, dt; coulomb_log = LOGARITHMS, RATES..., rng)
        rand(model.candidate_rng) # This repeats what a refused step leaves behind.
        advance!(model, dt)
        present = contents(fields(model.inner), model.species)
        @test isempty(differences(present, contents(fields(plain), others)))
        @test model.rng == rng
    end
    d = electromagnetic_diagnostics(model, model.species)
    @test (d.exact_source_time, d.collision_last_duration) == (Q(CAP) + Q(0.02), 0.02)
    in_directory() do directory
        save_mpi_checkpoint(directory, model)
        receiver = fresh(; OWN...)
        RANK == 1 && pop!(receiver.candidate_rng.vals)
        held = state(receiver)
        message = on_rank(1, "invalid cache storage")
        @test_throws message advance!(receiver)
        @test_throws message load_mpi_checkpoint!(receiver, directory)
        @test_throws message repartition_empic!(receiver, model)
        @test isempty(differences(state(receiver), held))
    end
    equal = started() # The report of equal steps does not repeat their length.
    d = electromagnetic_diagnostics(equal, equal.species)
    @test all(name -> !haskey(d, name), (:exact_source_time, :collision_last_duration))
    check_restart(() -> fresh(; OWN...), model -> advance!(model, 0.07))
end

merged(; changes...) = record -> merge(record, changes)

@testset "Fixed Coulomb clocks replay every fast interval with rank generators" begin
    message = "differs from its fixed fast intervals"
    options = (; OWN..., step_policy = :fixed)
    check_fixed_clock(electromagnetic_diagnostics, repartition_empic!, message, options)
end

# The type of this record allows an entry to be missing, so it must stay the same.
changed_work(change) = put(work -> typeof(work)(Tuple(change(work))), :endpoint_work)

@testset "The saved clock and work must fit together" begin
    thirds = (; field = (; n_sub = 3), dt = LONG)
    options = (; thirds..., split_policy = SYNCHRONOUS, step_policy = :variable)
    unstepped = (
        primed = false,
        last_dt = 0.0,
        time = 0.0,
        step = 0,
        source_time = 0.0,
        source_count = 0,
        source_elapsed = Q(0),
        source_previous_time = 0.0,
    )
    long = (last_dt = 3 / 8, time = 3 / 8, source_time = 3 / 8, source_elapsed = Q(3 / 8))
    more(part) = put(raise, part, :carried, :energy)
    witness = "invalid subcycled collisional EMPIC clock witness"
    check_restart(
        () -> fresh(; options...),
        model -> advance!(model, LONG / 2);
        refused = [
            "differs from the stored carried particle endpoint" =>
                put(raise, :inner, :species, 1, :v, 1, 1),
        ],
        refused_manifests = [
            "source ledger differs" => merged(; source_time = 0.2),
            witness => merged(; source_elapsed = Q(1) / 3),
            witness => merged(; source_previous_time = -1.0),
            "exceeds its saved macro cap" => merged(; long...),
            "differs from its step history" => put(raise, :source_elapsed),
            "invalid subcycled collisional EMPIC opening clock" =>
                merged(; source_previous_time = 1 / 32),
            "requires zero source time" => merged(; unstepped..., source_elapsed = Q(1)),
            "endpoint work must be zero" => merged(; unstepped...),
            "work layout differs" => merged(; endpoint_work = nothing),
            "invalid carried kinetic budget" => changed_work(put(nothing, :closing_before)),
            "invalid exact collisional EMPIC endpoint work" =>
                changed_work(put(big(1) // 0, :previous, :synchronous, :energy)),
            "work ledger differs" => changed_work(more(:cumulative)),
            "inconsistent opening work" => changed_work(more(:previous) ∘ more(:cumulative)),
            "inconsistent opening work" => changed_work(more(:opening) ∘ more(:cumulative)),
        ],
    )
    # From the second step on, the first steps must fit to the clock, too.
    model = advance!(advance!(fresh(; options...), LONG / 2))
    after(first_step) = merged(; source_elapsed = Q(first_step) + Q(LONG))
    # These equal shifts preserve closure and the last carried endpoint.
    shift(part) = put(x -> x + Q(1) / 3, part, :synchronous, :momentum, 1)
    impossible = changed_work(shift(:previous) ∘ shift(:cumulative))
    message = "invalid exact collisional EMPIC endpoint work"
    check_manifest(
        model,
        message => impossible,
        "latest fast clock does not replay" => merged(; source_previous_time = 1 / 32),
        "invalid subcycled collisional EMPIC opening clock" => merged(; source_previous_time = 0.0),
        "cannot tile with this subcycle count" => after(1 / 16),
        "first EMPIC interval was not representable" => after(Q(LONG / 2) + 3 * Q(2.0^-60)),
        "first EMPIC fast clock does not replay" => after(LONG / 4),
    )
    # Even after dividing by three, the shift remains dyadic. It is half
    # the smallest possible spacing between two resolved fast intervals.
    offset = 3 * Q(nextfloat(0.0))
    clock_error = "cannot tile with this subcycle count"
    check_manifest(
        advance!(model),
        clock_error => put(t -> t + offset, :source_elapsed),
        "exceeds the rounded elapsed bound" => put(time -> time + Q(LONG / 4), :source_elapsed),
    )
    diagnostic = electromagnetic_diagnostics(model, model.species)
    @test diagnostic.exact_source_time == 5 * Q(LONG) / 2
    model.source_elapsed += offset
    held = state(model)
    @test_throws clock_error electromagnetic_diagnostics(model, model.species)
    @test_throws clock_error advance!(model, 0)
    @test_throws clock_error advance!(model)
    @test isempty(differences(state(model), held))
    model.source_elapsed -= offset
    # Saved charged populations replace stale neutral destination particles.
    in_directory() do directory
        save_mpi_checkpoint(directory, model)
        foreach(ps -> ps.q = 0, model.species)
        @test load_mpi_checkpoint!(model, directory) === model
        @test all(ps -> !iszero(ps.q), model.species)
    end
    model.endpoint_work = impossible((endpoint_work = model.endpoint_work,)).endpoint_work
    @test_throws message advance!(model, 0)
    idle = advance!(started(; options..., coulomb_log = 0))
    fabricated = changed_work(more(:previous) ∘ more(:cumulative))
    check_manifest(idle, "inactive collisional EMPIC cannot record collision work" => fabricated)

    # Taking the full cap twice fixes the first six fast additions.
    # Both adjacent opening times still reach the same final clock.
    advance!(idle)
    @test idle.source_previous_time == 3 / 8
    @test idle.source_time == 9 / 16
    exhausted = "clocks differ from the exhausted cap"
    check_manifest(
        idle,
        exhausted => put(prevfloat, :source_previous_time),
        exhausted => put(nextfloat, :source_previous_time),
        "clocks violate the fast-step bounds" => merged(;
            source_previous_time = nextfloat(3 / 8),
            source_elapsed = Q(9 / 16) - 3 * Q(2.0^-56),
        ),
    )
    idle.source_previous_time = prevfloat(idle.source_previous_time)
    held = state(idle)
    @test_throws exhausted electromagnetic_diagnostics(idle, idle.species)
    @test_throws exhausted advance!(idle, 0)
    @test_throws exhausted advance!(idle)
    @test isempty(differences(state(idle), held))
    check_manifest(
        started(; thirds...),
        "only a carried closing impulse" => changed_work(more(:opening)),
        "only a carried closing impulse" =>
            changed_work(put(raise, :closing, :synchronous, :energy)),
    )
    check_manifest(
        started(),
        "carried interval differs from fixed dt" => merged(; last_dt = 0.05),
        "differs from its fixed fast intervals" => merged(; time = 0.15, source_time = 0.15),
        "source step must lie in" => merged(; step = 2^32, source_count = 2^32),
    )
end

# Ions that stay where they are cannot collide.
const FIXED = (; field = (; mobile = [true, false]), coulomb_log = [1.0 0.0; 0.0 0.0])
function resting()
    mine = share(plasma())
    foreach(v -> fill!(v, 0), mine[2].v)
    return mine
end

@testset "Every rank learns of an argument that one rank refuses" begin
    mine, still = share(plasma()), resting()
    build(; options...) = colliding(mine; options...)
    positive = "must be finite and positive"
    advanced = step_empic!(init_empic!(electromagnetic(mine), mine), mine, CAP)
    check_inputs(
        "requires nonrelativistic velocities" => () -> build(; field = (; relativistic = true)),
        "requires all-mobile EMPIC populations" =>
            () -> colliding(still; FIXED..., coulomb_log = 2),
        "require zero incident Coulomb logarithms" =>
            () -> colliding(still; FIXED..., coulomb_log = LOGARITHMS),
        "before inner stepping" => () -> wrap(advanced, mine),
        "zero background and neutrality=:require" =>
            () -> build(; field = (; neutrality = :neutralize)),
        "zero background and neutrality=:require" =>
            () -> build(; field = (; background_charge = 1)),
        "must tile exactly" => () -> build(; field = (; n_sub = 3)),
        on_rank(1, "must be symmetric") =>
            () -> build(; coulomb_log = faulty([1 2; 3 1], LOGARITHMS)),
        on_rank(1, "dt $positive") => () -> build(; dt = faulty(0, CAP)),
        on_rank(1, "before conversion") => () -> build(; dt = short_interval()),
        on_rank(1, "must be :fixed or :variable") =>
            () -> build(; step_policy = faulty(:free, :fixed)),
        on_rank(1, "strictly sub-CFL") => () -> build(; dt = faulty(0.25, CAP)),
        on_rank(1, "epsilon0 $positive") => () -> build(; epsilon0 = faulty(-1, 1 / 2)),
        on_rank(1, "weight_to_number $positive") =>
            () -> build(; weight_to_number = faulty(0, 1 / 2)),
        on_rank(1, "must resolve equally") => () -> build(; epsilon0 = faulty(1, 1 / 2)),
        on_rank(1, "u_floor $positive") => () -> build(; u_floor = faulty(0, 1e-2)),
        on_rank(1, "angle_law must be") => () -> build(; angle_law = faulty(:nanbu, :takizuka_abe)),
        on_rank(1, "in the UInt64 range") => () -> build(; collision_seed = faulty(-1, SEED)),
        on_rank(1, "collisional EMPIC split policy differs") =>
            () -> build(; split_policy = faulty(:strang, CARRIED)),
        on_rank(1, "integer-endpoint collisional EMPIC requires collision_seed") =>
            () -> build(; OWN..., split_policy = faulty(SYNCHRONOUS, CARRIED)),
        on_rank(1, "unknown global collision stream policy") =>
            () -> build(; collision_stream = faulty(:philox, SHA)),
        on_rank(1, "configuration differs") =>
            () -> build(; split_policy = faulty(SYNCHRONOUS, CARRIED)),
    )
end

@testset "A refused call changes nothing on any rank" begin
    model = started(; field = (; n_sub = 3), dt = LONG)
    free = started(; field = (; n_sub = 3), dt = LONG, step_policy = :variable)
    before = state(model)
    check_inputs(
        on_rank(1, "before conversion") => () -> advance!(model, short_interval(model.dt)),
        on_rank(1, "requires its fixed dt") => () -> advance!(model, faulty(LONG / 2, LONG)),
        "must tile exactly" => () -> advance!(free, 0.1),
        "particle sets and q/m are fixed" => () -> init!(model, share(plasma())),
        "repartition must be Bool" => () -> load_mpi_checkpoint!(model, "none"; repartition = 1),
    )
    @test advance!(model, 0) === model
    @test isempty(differences(state(model), before))

    raw() = colliding(share(plasma()))
    motionless() = advance!(start!(colliding(resting(); FIXED...)))
    subcycled() = started(; field = (; n_sub = 3), dt = LONG)
    store(model) = in_directory(directory -> save_mpi_checkpoint(directory, model))
    for (message, operation, build, damage!) in (
        (
            "initialize distributed collisional EMPIC",
            advance!,
            raw,
            m -> init_empic!(m.inner, m.species),
        ),
        (
            "source ledger differs from its inner clock",
            advance!,
            started,
            m -> step_empic!(m.inner, m.species, CAP),
        ),
        ("mobility is fixed", advance!, motionless, m -> m.inner.mobile[2] = true),
        (
            "source step must lie in",
            advance!,
            subcycled,
            m -> m.inner.step[] = m.source_count = typemax(UInt32),
        ),
        (
            "differs from the stored carried particle endpoint",
            store,
            () -> started(; split_policy = SYNCHRONOUS),
            m -> RANK == 1 && (m.species[1].v[1][1] += 1),
        ),
    )
        damaged = build()
        damage!(damaged)
        held = state(damaged)
        @test_throws message operation(damaged)
        @test isempty(differences(state(damaged), held))
    end

    other = target(; grid = pencils(; process_grid = SLICES), split_policy = SYNCHRONOUS)
    before = state(other)
    @test_throws "schema does not match the model" repartition_empic!(other, started())
    @test isempty(differences(state(other), before))
end
