# Charged particles that collide and move in their electromagnetic field. The reference repeats the
# stages of the guide with the electromagnetic model and the collision operator, which have tests
# of their own.
using HybridPlasmaPIC, Test, Main.TestSupport
include("support/collisions.jl")
include("../models/support/saved_states.jl")
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const COULOMB = (; epsilon0 = 1 / 4, weight_to_number = 1 / 4, u_floor = 1e-2)
const LINE = FourierGrid((4,), (2.0,))
const PLANE = FourierGrid((4, 3), (2.0f0, 1.8f0))
const CAP = 0.1
const CARRIED = (; collision_velocity_policy = :carried_fast_half)
const INTEGER = (; collision_velocity_policy = :integer_endpoint)
const FULL = (; collision_velocity_policy = :full_time_endpoint)
const HALVES = (; split = :coulomb_field_coulomb)
const TOLERANCE = (x = 1 / 2, v = 1 / 2, E = 1 / 2, B = 1 / 2, clock = 1e-13)
const CONTROL = (
    pair = :projected_euler_heun_v1,
    metric = :component_max_v1,
    domain = :cic_tsc_continuous_v1,
    atol = TOLERANCE,
    rtol = map(zero, TOLERANCE),
    h_min = 1 / 1024,
    h_max = 1 / 4,
    max_trials = 1000,
    max_force_evals = 10_000,
    max_deposits = 100_000,
    max_fft_calls = 100_000,
    max_report_cells = 1_000_000,
)
const SCALAR = (; coulomb_log = 1.5)
const COUPLED = (; species_dt = [CAP, CAP], event_budget = 64, error_control = CONTROL)
const SHORTER = (; error_control = (; CONTROL..., h_max = 1 / 16))
const CALENDAR = (; species_dt = [0.05, 0.08], event_budget = 64)
const SWAPPED = (; species_dt = [0.08, 0.05])
# The grid, the shape, whether fixed charges take part, the options of both models, the intervals,
# the options that change after the first step, and the format of the files in the guide.
const CASES = (
    carried = (LINE, CIC(), false, (;), (; CARRIED..., SCALAR...), (CAP, CAP), (;), 1),
    subcycled = (
        PLANE,
        PCS(),
        true,
        (; n_sub = 2),
        (; CARRIED..., rng = MersenneTwister(6)),
        (CAP, CAP),
        (;),
        8,
    ),
    integer = (
        LINE,
        TSC(),
        false,
        (; n_sub = 2, species_stride = [1, 2]),
        (; INTEGER..., HALVES..., rng = MersenneTwister(7)),
        (0.1, 0.05, 0.05),
        (; species_stride = [2, 1]),
        2,
    ),
    events = (LINE, CIC(), true, CALENDAR, INTEGER, (0.1, 0.05, 0.05), SWAPPED, 7),
    event_halves = (
        LINE,
        CIC(),
        false,
        CALENDAR,
        (; INTEGER..., HALVES...),
        (CAP, CAP),
        SWAPPED,
        3,
    ),
    coupled = (LINE, CIC(), true, COUPLED, FULL, (CAP, CAP), SHORTER, 5),
    two_sided = (
        LINE,
        TSC(),
        false,
        COUPLED,
        (; FULL..., HALVES..., angle_law = :exact_mean),
        (CAP, CAP),
        SHORTER,
        9,
    ),
)

"""
Return electrons and ions at random places. Their unequal weights balance the charge exactly. Fixed
charges come with a background of the opposite charge.
"""
function plasma(g::FourierGrid{D,T}, fixed) where {D,T}
    rng, kinds = Xoshiro(1), [(-1, 1, 8), (2, 4, 4), (1, 9, 2)]
    return map(kinds[1:(fixed ? 3 : 2)]) do (q, m, per_cell)
        ps = ParticleSet{D,T}(per_cell * prod(g.n); q, m)
        foreach((x, L) -> x .= L .* rand!(rng, x), ps.x, g.L)
        m == 9 || foreach(v -> v .= T(0.4) .* randn!(rng, v), ps.v)
        ps.weight .= repeat(T[1/64, 3/64]; outer = nparticles(ps) ÷ 2)
        return ps
    end
end

# Fixed charges have no intervals of their own.
rows(options, fixed) = map(v -> v isa Vector && fixed ? [v; 0] : v, options)
function field_model(name, species, options = CASES[name][4])
    g, shape = CASES[name]
    fixed = length(species) == 3
    background_charge = fixed ? -1 / 16 / prod(g.dx) : 0
    mobile = [true, true, false][eachindex(species)]
    known = (; c = 2, shape, mobile, background_charge, rows(options, fixed)...)
    es = EMPIC(g, species; known...)
    foreach(fill!, es.B, (0.2, 0, 0.3))
    return es
end
function usual(name, fixed)
    coulomb_log = fixed ? [LOGARITHMS zeros(2); 0 0 0] : LOGARITHMS
    return (; dt = CAP, COULOMB..., rng = Xoshiro(5), coulomb_log, CASES[name][5]...)
end

"Return a model that has not started, and its particles."
function build(
    name;
    fixed = CASES[name][3],
    species = plasma(CASES[name][1], fixed),
    fields = CASES[name][4],
    inner = field_model(name, species, fields),
    options...,
)
    return CollisionalEMPICStepper(inner, species; usual(name, fixed)..., options...), species
end
function start(name; options...)
    st, species = build(name; options...)
    return init!(st, species), species
end
advance!(st, species) = step!(st, species, CAP)
function started(name; options...)
    st, species = start(name; options...)
    return advance!(st, species), species
end

@testset "Persistent collision kicks round the signed interval only at output" begin
    for T in (Float32, Float64)
        ps = ParticleSet{1,T}(1; q = 2, m = 3)
        kick(v, E, B, lag) =
            H._collisional_empic_phase_kick(v, E, B, H._collisional_empic_kick_inputs(ps, lag)...)
        # A direct exact solve of the centred equation is independent of the
        # two cross products of the Boris implementation.
        rng = Xoshiro(42)
        vector() = ntuple(_ -> randn(rng, T), 3)
        for delay in (1 // 7, -3 // 5, 5 // 32), _ = 1:8
            v, E, B = vector(), vector(), vector()
            a = Q(delay) / 3
            x, y, z = map(Q, B)
            turn = a * [0 z -y; -z 0 x; y -x 0]
            expected = (I - turn) \ ((I + turn) * Q[v...] + 2a * Q[E...])
            @test kick(v, E, B, Q(delay)) === Tuple(T.(expected))
        end
        # A half ulp at one, then a positive correction too small to survive
        # conversion of the lag to either grid precision.
        rest = (zero(T), zero(T), zero(T))
        field = (eps(T) / 2, zero(T), zero(T))
        v = (one(T), zero(T), zero(T))
        half = Q(3 // 2)
        @test kick(v, field, rest, half) === v
        @test kick(v, field, rest, half + 1 // big(2)^160) === (nextfloat(one(T)), v[2], v[3])
        @test kick(v, (-one(T), v[2], v[3]), rest, half) === rest
        @test_throws "exceeds numeric range" kick(v, v, rest, Q(big(2)^1100))
    end
end

# The velocities of a population belong to another time than its places. Shift them to the time of
# the places for the collisions.
function collide_at_boundary!(collide!, known, species)
    (; g, shape, E) = known
    offsets = electromagnetic_diagnostics(known, species).velocity_time_offsets
    turn = curl!(map(zero, known.B), E, g)
    B = map((b, r) -> b .- known.last_sub_dt[] / 2 .* r, known.B, turn)
    shift!(sign) =
        foreach(species, offsets) do ps, offset
            iszero(offset) || kick!(ps, E, B, g, shape, -sign * offset)
        end
    work = collide_in_phase!(collide!, shift!, species)
    schedule = known.collection.schedule
    # A model with a calendar would refuse velocities that others have changed.
    if hasproperty(schedule, :shadow)
        foreach((copy, ps) -> foreach(copyto!, copy.v, ps.v), schedule.shadow.species, species)
    end
    return work
end

# Advance the reference. Return its model and what the collisions before and after the fields add.
function follow!(name, known, species, dt, rng, change)
    options = usual(name, length(species) == 3)
    (; coulomb_log, collision_velocity_policy) = options
    angle_law = get(options, :angle_law, :takizuka_abe)
    h, two = typeof(known.c)(dt), haskey(options, :split)
    duration = two ? h / 2 : h
    rates = (; COULOMB..., coulomb_log, angle_law, rng)
    collide!() = collide_coulomb!(species, known.g, duration; rates...)
    if collision_velocity_policy === :full_time_endpoint
        before = totals(species)
        two && collide!()
        opening = totals(species) - before
        # All velocities belong to the time of the fields, so a new model can go on from here.
        fresh = field_model(name, species)
        foreach(copyto!, (fresh.E..., fresh.B...), (known.E..., known.B...))
        init_empic!(fresh, species)
        isempty(change) || set_empic_schedule!(fresh; change...)
        step_empic!(fresh, species, h)
        before = totals(species)
        collide!()
        return fresh, [opening, totals(species) - before]
    end
    isempty(change) || set_empic_schedule!(known; change...)
    if collision_velocity_policy === :integer_endpoint
        opening = two ? collide_at_boundary!(collide!, known, species) : zeros(Q, 2)
        step_empic!(known, species, h)
        return known, [opening, collide_at_boundary!(collide!, known, species)]
    end
    step_empic!(known, species, h)
    collide!()
    return known, nothing
end

field_energy_of(es) = prod(Q, es.g.dx) / 2 * (squares(es.E) + Q(es.c)^2 * squares(es.B))
squares(field) = sum(f -> sum(abs2, Q.(f)), field)
energy(es, species) = totals(species)[1] + field_energy_of(es)

# The reported work of the collisions must agree with the work in the reference.
function check_work(name, st, species, works, total, first_energy)
    d, T = electromagnetic_diagnostics(st, species), typeof(st.dt)
    near(a, b) = maximum(abs, a - b) <= 256eps(T) * totals(species)[1]
    two = st.split === :coulomb_field_coulomb
    @test d.split_policy == st.split
    if name in (:coupled, :two_sided)
        @test near(flat(d.endpoint_coulomb.last), sum(works))
        @test near(flat(d.endpoint_coulomb.total), total)
        @test d.represented_energy_change == energy(st.inner, species) - first_energy
        @test (d.collision_last_duration, d.collision_velocity_time_offset) == (T(CAP), 0)
        @test haskey(d, :opening_coulomb) == two
        two && @test near(flat(d.opening_coulomb), works[1])
        two && @test near(flat(d.closing_coulomb), works[2])
    elseif works !== nothing
        @test near([d.last_synchronous_collision_work, d.last_carried_collision_work], sum(works))
        cumulative = [d.cumulative_synchronous_collision_work, d.cumulative_carried_collision_work]
        @test near(cumulative, total)
        @test haskey(d, :last_initial_carried_collision_work) == two
        two || return
        initial = [d.last_initial_synchronous_collision_work, d.last_initial_carried_collision_work]
        @test near(initial, works[1])
    elseif name === :subcycled
        @test d.collision_last_duration == T(CAP)
        @test d.collision_velocity_time_offset == -Q(T(CAP) / 2) / 2
    end
end

@testset "Every step follows the documented stages, $name" for name in keys(CASES)
    g, _, fixed, _, _, intervals, change, schema = CASES[name]
    st, species = start(name)
    particles = plasma(g, fixed)
    known, rng = init_empic!(field_model(name, particles), particles), copy(usual(name, fixed).rng)
    T, first_energy, total = typeof(st.dt), energy(st.inner, species), nothing
    miss(a, b) = maximum(map((a, b) -> maximum(abs, a .- b), a, b)) / 256eps(T)
    for (k, dt) in enumerate(intervals)
        new = k == 1 ? (;) : rows(change, fixed)
        known, works = follow!(name, known, particles, dt, rng, new)
        isempty(new) || @test set_empic_schedule!(st; new...) === st
        @test step!(st, species, dt) === st
        @test miss(st.inner.E, known.E) <= 1
        @test miss(st.inner.B, known.B) <= 1
        @test miss(st.inner.J, known.J) <= 1
        @test all(i -> miss(species[i].x, particles[i].x) <= 1, eachindex(species))
        @test all(i -> miss(species[i].v, particles[i].v) <= 1, eachindex(species))
        @test next(st.rng) == next(rng)
        works === nothing || (total = total === nothing ? sum(works) : total + sum(works))
        check_work(name, st, species, works, total, first_energy)
    end
    @test st.source_count == length(intervals)
    @test st.source_time ≈ sum(intervals) rtol = 8eps(T)
    fixed && @test all(v -> all(iszero, v), species[3].v)
    @test H._checkpoint_state(st, species).schema == schema
    policies = (
        carried = 1,
        subcycled = 1,
        integer = 2,
        events = 1,
        event_halves = 2,
        coupled = 3,
        two_sided = 4,
    )
    @test H._checkpoint_state(st, species).split_policy == policies[name]
end

@testset "Documented format numbers" begin
    number(name; options...) = H._collisional_empic_schema(build(name; options...)[1])
    policies = (:integer, :events, :coupled, :two_sided)
    @test [number(name; fixed) for fixed in (false, true), name in policies] == [2 3 4 9; 6 7 5 10]
    @test number(:carried; fixed = true, coulomb_log = 0) == 8
    @test number(:subcycled; fixed = false) == 8
end

const QUIET = (:carried, :events, :two_sided)
@testset "Without collisions the electromagnetic model remains, $name" for name in QUIET
    g, _, fixed = CASES[name]
    coulomb_log = name === :carried ? 0 : zeros(2 + fixed, 2 + fixed)
    silent() = start(name; coulomb_log)
    st, species = silent()
    particles = plasma(g, fixed)
    known = init_empic!(field_model(name, particles), particles)
    advance!(st, species)
    step_empic!(known, particles, CAP)
    state(es, species) = contents(es.E, es.B, es.J, species)
    @test isempty(differences(state(st.inner, species), state(known, particles)))
    @test next(st.rng) == next(usual(name, fixed).rng)
    name === :two_sided || continue
    refused = ["inactive full-time Coulomb endpoint" => put(Xoshiro(1), :source_rng_before)]
    check_restart(silent, advance!; refused)
end

const FAILING = (:events, :two_sided)
@testset "A step that fails late changes nothing, not even random draws, $name" for name in FAILING
    # Two electrons with opposite velocities along z are alone in the last cell. They carry no
    # current and feel no force along z. Collisions in the other cells have drawn numbers when
    # their relative velocity overflows.
    st, species = build(name)
    foreach(species) do ps
        ps.x[1] .= 0.25 .+ 0.4 .* ps.x[1]
        fill!(ps.v[3], 0)
    end
    pair = [1, 3] # The weights of these two are equal.
    electrons = species[1]
    electrons.x[1][pair] .= 1.75
    foreach(v -> v[pair] .= 0, electrons.v)
    electrons.v[3][pair] .= (0.6, -0.6) .* floatmax()
    fill!(st.inner.B[1], 0)
    init!(st, species)
    check_rejected(() -> advance!(st, species), "relative velocity exceeds", st, species)
end

@testset "Retry after the opening half collision, $name" for name in (:event_halves, :two_sided)
    st, species = start(name; fixed = true)
    # Both mobile rows make a decision, leaving no room for the first field interval.
    set_empic_schedule!(st; event_budget = 2)
    message =
        name === :event_halves ? "persistent event/counter budget exhausted" :
        "coupled accepted interval/event budget exhausted"
    check_rejected(() -> advance!(st, species), message, st, species)
    set_empic_schedule!(st; event_budget = 64)
    advance!(st, species)
    clean = started(name; fixed = true)
    @test isempty(differences(saved_state(st, species), saved_state(clean...)))
end

@testset "Restart" begin
    match(name) = "collisional EMPIC checkpoint $name must match the destination"
    also(; more...) = record -> merge(record, more)
    halve(x) = x / 2
    later = put(nextfloat, :source_time) ∘ put(nextfloat, :inner, :time)
    wrong_clock = "clock differs from its fast-step history" => later
    refused = [
        "unsupported collisional EMPIC checkpoint schema" => put(2, :schema),
        "collision phase does not match" => put(:integer_endpoint, :collision_velocity_policy),
        "same Julia runtime" => put(v"1.0", :runtime, :julia),
        "must be an initialized completed boundary" => put(false, :initialized),
        match("dt") => put(raise, :dt),
        match("epsilon0") => put(raise, :epsilon0),
        match("weight_to_number") => put(raise, :weight_to_number),
        match("u_floor") => put(raise, :u_floor),
        match("angle law") => put(:exact_mean, :angle_law),
        match("Coulomb logarithms") => put(raise, :coulomb_log),
        match("field configuration") => put(raise, :inner, :c),
        "source ledger must match its field clock" => put(raise, :source_count),
        "history does not match its timestep policy" =>
            put(halve, :inner, :last_dt) ∘ put(halve, :inner, :last_sub_dt),
        wrong_clock,
        "counts, charges and masses must match" => put(raise, :inner, :species, 1, :m),
        match("RNG algorithm") => put(MersenneTwister(1), :rng),
        "nonzero recurrence state" => put(Xoshiro(0, 0, 0, 0), :rng),
        "unexpected full-time Coulomb opening RNG" => also(; source_rng_before = nothing),
        "cannot contain endpoint work" => also(; last_work = nothing),
        "unexpected carried integer-endpoint opening" => also(; last_initial_work = nothing),
    ]
    check_restart(() -> start(:carried), advance!; refused)
    check_restart(() -> start(:subcycled), advance!; refused = [wrong_clock])
    refused = [
        wrong_clock,
        "requires a dividing stride" => put(3CAP / 4, :inner, :last_species_dt, 1),
        "require initial work" => put(nothing, :last_initial_work),
        "must contain two finite exact values" => put(big(1) // 0, :last_work, 1),
        "first-step work must match" => put(raise, :last_work, 1),
        "first collision must use the physical time level" => put(raise, :last_initial_work, 1),
    ]
    check_restart(() -> start(:integer), advance!; refused)
    early = "cannot have work before a source step"
    check_damage(start(:integer), early => put(raise, :cumulative_work, 1))
    neutral = plasma(LINE, false)
    foreach(ps -> ps.q = 0, neutral)
    inactive = started(:integer; species = neutral)
    advance!(inactive...)
    check_damage(inactive, early => put(raise, :cumulative_work, 1))
    check_restart(() -> start(:events), advance!)
    refused = [
        "full-time Coulomb checkpoint inventory differs" => also(; more = 1),
        "requires both Xoshiro states" => put(nothing, :source_rng_before),
        "velocity or RNG transition differs" => put(Xoshiro(9), :source_rng_before),
    ]
    check_restart(() -> start(:coupled), advance!; refused)
    early = "initial full-time Coulomb state has an opening RNG"
    check_damage(start(:coupled), early => put(Xoshiro(9), :source_rng_before))
    phase(change, path...) = put(change, :inner, :coupled_phase, path...)
    opening(change, path...) = phase(change, :report, :opening_coulomb, path...)
    refused = [
        "opening velocities differ from replay" => put(Xoshiro(9), :source_rng_before),
        "transfer does not close" => phase(raise, :endpoint_coulomb, :total, :energy),
        "opening Coulomb represented transfer differs" => opening(raise, :transfer, :energy),
    ]
    check_restart(() -> start(:two_sided), advance!; refused)
end

@testset "Full-time Coulomb replays the recorded weight policy" begin
    grid, species, options = rare_recoil()
    inner = EMPIC(grid, species; c = 2, shape = CIC(), COUPLED..., species_dt = fill(options.dt, 2))
    st = CollisionalEMPICStepper(inner, species; options..., FULL...)
    check_recoil_replay(st, species, "velocity or RNG transition differs from replay"; legacy = 1)

    grid, species, options = rare_recoil()
    inner = EMPIC(grid, species; c = 2, shape = CIC(), COUPLED..., species_dt = fill(options.dt, 2))
    st = CollisionalEMPICStepper(inner, species; options..., FULL..., HALVES...)
    check_recoil_replay(st, species, "opening velocities differ from replay")
end

@testset "Collision work uses the represented particle moments" begin
    # The second step has a cumulative history distinct from the latest transfer.
    third = Q(1) / 3
    message = "work requires power-of-two denominators"
    for name in (:integer, :event_halves)
        st, species = started(name)
        advance!(st, species)
        check_damage(
            (st, species),
            message => put(third, :last_work, 1),
            message => put(third, :last_initial_work, 2),
            message => put(third, :cumulative_work, 1),
        )
        saved = H._checkpoint_state(st, species)
        st.cumulative_work = (third, st.cumulative_work[2])
        @test_throws message electromagnetic_diagnostics(st, species)
        @test_throws message step!(st, species, 0)
        H._restore_checkpoint_state!(st, species, saved)
        @test H._checkpoint_state(st, species).cumulative_work == saved.cumulative_work
    end

    # Alter both earlier and cumulative momentum so the latest transfer still closes.
    run = started(:two_sided)
    advance!(run...)
    shift(part) = put(x -> x + third, :inner, :coupled_phase, :endpoint_coulomb, part, :momentum, 1)
    check_damage(run, message => shift(:previous) ∘ shift(:total))
end

@testset "Refused models" begin
    ions = plasma(LINE, false)
    used = init_empic!(field_model(:carried, ions), ions)
    step_empic!(used, ions, CAP)
    with(name = :carried; options...) = () -> build(name; options...)
    positive = "must be finite and positive"
    check_inputs(
        "unknown collisional EMPIC velocity policy" => with(; collision_velocity_policy = :late),
        "require synchronous EMPIC" => with(:events; CARRIED...),
        "require synchronous, dividing or persistent-event" => with(:coupled; INTEGER...),
        "require smooth CIC/TSC/PCS coupled EMPIC" => with(:events; FULL...),
        "requires nonrelativistic EMPIC" => with(; fields = (; relativistic = true)),
        "requires neutrality = :require" => with(; fields = (; neutrality = :neutralize)),
        "requires integer or full-time endpoints" => with(; HALVES...),
        "from an unadvanced inner state" => with(; species = ions, inner = used),
        "dt $positive" => with(; dt = 0),
        "epsilon0 $positive" => with(; epsilon0 = 0),
        "weight_to_number $positive" => with(; weight_to_number = -1),
        "requires equal resolved epsilon0 and weight_to_number" => with(; epsilon0 = 1),
        "u_floor $positive" => with(; u_floor = 0),
        "angle_law must be" => with(; angle_law = :nanbu),
        "coulomb_log must be symmetric" => with(; coulomb_log = [1 2; 3 1]),
        "requires all-mobile EMPIC populations" => with(:subcycled; SCALAR...),
        "require zero incident Coulomb logarithms" => with(:subcycled; coulomb_log = ones(3, 3)),
        "requires Xoshiro or MersenneTwister" => with(; rng = Random.default_rng()),
        "requires Random.Xoshiro" => with(:coupled; rng = MersenneTwister(1)),
        "nonzero recurrence state" => with(; rng = Xoshiro(0, 0, 0, 0)),
        "matching the grid dimension and precision" =>
            with(; inner = field_model(:carried, ions), species = plasma(PLANE, false)),
        "requires ordinary Vector particle storage" => with(; species = map(viewed, ions)),
        "gradual underflow" => () -> without_subnormals(with()),
    )
end

@testset "Refused steps" begin
    st, species = started(:carried)
    for (message, operation) in (
        "exceeds or disagrees with its dt policy" => () -> step!(st, species, CAP / 2),
        "requires nonnegative dt" => () -> step!(st, species, -CAP),
        "species count is fixed" => () -> advance!(st, species[1:1]),
        "identities and order are fixed" => () -> advance!(st, reverse(species)),
        "changing proposals requires" => () -> set_empic_schedule!(st; species_stride = [1, 1]),
    )
        check_rejected(operation, message, st, species)
    end
    st.busy[] = true
    archive = tempname()
    for operation in (
        () -> init!(st, species),
        () -> advance!(st, species),
        () -> set_empic_schedule!(st),
        () -> electromagnetic_diagnostics(st, species),
        () -> save_checkpoint(archive, st, species),
        () -> load_checkpoint!(st, species, archive),
        () -> load_archive!(st, species, archive),
    )
        @test_throws "concurrent or reentrant" operation()
    end
    st.busy[] = false

    st, species = started(:subcycled)
    tiny = () -> step!(st, species, 1e-60)
    check_rejected(tiny, "must not underflow at grid precision", st, species)
    st.coulomb_log[1] = 9
    @test_throws "Coulomb logarithms are fixed" advance!(st, species)

    st, species = started(:coupled)
    for (message, operation) in (
        "exceeds its dt cap" => () -> step!(st, species, 2CAP),
        "through its collisional owner" => () -> step_empic!(st.inner, species, CAP),
        "through its collisional owner" => () -> init_empic!(st.inner, species),
    )
        check_rejected(operation, message, st, species)
    end

    @test_throws "initialize collisional EMPIC before use" advance!(build(:carried)...)
    grow!(ps) = foreach(a -> push!(a, a[1]), H._sce_particle_arrays(ps))
    for (message, change!) in (
        "ledger does not match its field clock" =>
            (st, species) -> step_empic!(st.inner, species, CAP),
        "particle counts are fixed" => (st, species) -> grow!(species[1]),
        "charges and masses are fixed" => (st, species) -> species[1].m = 3,
        "field configuration is fixed" => (st, species) -> st.inner.c = 3,
        "physical fields must be finite" => (st, species) -> st.inner.E[1][2] = NaN,
    )
        st, species = started(:carried)
        change!(st, species)
        @test_throws message advance!(st, species)
    end
end

@testset "A step of length zero changes nothing, $name" for name in (:carried, :coupled)
    st, species = started(name)
    before = saved_state(st, species)
    @test step!(st, species, 0) === st
    @test isempty(differences(saved_state(st, species), before))
end

@testset "The exact source calendar limits earlier collision intervals" begin
    for name in (:events, :event_halves, :coupled, :two_sided)
        run = started(name)
        step!(run..., CAP / 2)
        saved = H._checkpoint_state(run...)
        target = start(name; dt = CAP / 2)
        before = saved_state(target...)
        @test_throws "earlier requests exceed the dt cap" H._restore_checkpoint_state!(
            target...,
            merge(saved, (dt = CAP / 2,)),
        )
        @test isempty(differences(saved_state(target...), before))
        H._restore_checkpoint_state!(run..., saved)
        @test first(run).source_count == 2
    end
end

@testset "The first subdivided macro can skip a represented clock" begin
    for fields in ((; n_sub = 3), (; n_sub = 3, species_stride = [1, 3]))
        run = start(:integer; fields)
        step!(run..., 3 / 32)
        step!(run..., 3 / 128)
        # The next larger first request advances the closing clock by two ulps.
        @test first(run).source_time == 15 / 128
        shift = put(nextfloat, :source_time) ∘ put(nextfloat, :inner, :time)
        check_damage(run, "clock cannot follow its first macro" => shift)
        H._restore_checkpoint_state!(run..., H._checkpoint_state(run...))
        @test first(run).source_count == 2
    end
end

@testset "The variable clock obeys the cap on every earlier fast step" begin
    for fields in ((;), CASES.integer[4])
        run = started(:integer; fields)
        step!(run..., CAP / 2)
        @test first(run).source_count == 2
        # The first step already used the cap. The second was half as long.
        shift = put(2CAP, :source_time) ∘ put(2CAP, :inner, :time)
        check_damage(run, "clock violates the fast-step bounds" => shift)
    end
    for T in (Float32, Float64)
        # An unattainable upper bound does not exclude shorter intervals.
        bound(h, t) = H._fixed_step_replayed_time(h, 2, t; saturate = true)
        @test bound(one(T), T(2)^precision(T)) == T(2)^precision(T)
        @test isinf(bound(floatmax(T), zero(T)))
        @test_throws "fixed timestep clock cannot reach" H._fixed_step_replayed_time(floatmax(T), 2)
    end
end
