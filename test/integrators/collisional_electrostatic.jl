# Charged particles that collide and move in their electrostatic field. The reference repeats the
# stages of the guide with the electrostatic model and the collision operator, which have tests of
# their own.
using HybridPlasmaPIC, Test, Main.TestSupport
include("support/collisions.jl")
include("../models/support/saved_states.jl")
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const COULOMB = (; epsilon0 = 1 / 4, weight_to_number = 1 / 4, u_floor = 1e-2)
const SYNCHRONOUS = (; split = :coulomb_verlet_coulomb)
const ACCOUNTED = (; SYNCHRONOUS..., source_accounting = true)
const LINE = FourierGrid((4,), (2.0,))
const PLANE = FourierGrid((4, 3), (2.0f0, 1.8f0))
const BOX = FourierGrid((3, 2, 2), (1.5, 1.2, 0.8))
const CAP = 0.1
# The number at the end identifies the format of the files in the guide.
const CASES = (
    lie = (LINE, CIC(), (; rng = Xoshiro(5), coulomb_log = 1.5), 1),
    synchronous = (
        PLANE,
        PCS(),
        (;
            SYNCHRONOUS...,
            rng = MersenneTwister(6),
            coulomb_log = LOGARITHMS,
            angle_law = :exact_mean,
        ),
        2,
    ),
    accounted = (BOX, TSC(), (; ACCOUNTED..., rng = Xoshiro(7), coulomb_log = LOGARITHMS), 3),
)

"Return electrons and ions at random places. Their unequal weights balance the charge exactly."
function plasma(g::FourierGrid{D,T}) where {D,T}
    rng = Xoshiro(1)
    return map([(-1, 1, 8), (2, 4, 4)]) do (q, m, per_cell)
        ps = ParticleSet{D,T}(per_cell * prod(g.n); q, m)
        foreach((x, L) -> x .= L .* rand!(rng, x), ps.x, g.L)
        foreach(v -> v .= T(0.4) .* randn!(rng, v), ps.v)
        ps.weight .= repeat(T[1/64, 3/64]; outer = nparticles(ps) ÷ 2)
        return ps
    end
end

field_model(name, species) = ElectrostaticPIC(CASES[name][1], species; shape = CASES[name][2])
"Return a model that has not started, and its particles."
function build(
    name;
    species = plasma(CASES[name][1]),
    inner = field_model(name, species),
    options...,
)
    usual = (; dt = CAP, COULOMB..., CASES[name][3]...)
    return CollisionalElectrostaticPIC(inner, species; usual..., options...), species
end
function start(name; options...)
    st, species = build(name; options...)
    return init!(st, species), species
end
function started(name; options...)
    st, species = start(name; options...)
    return step!(st, species), species
end

"The exact energy and momentum of the particles and the field."
function budget(species, E, g)
    field = prod(Q, g.dx) / 2 * sum(e -> sum(abs2, Q.(e)), E)
    return totals(species) .+ [field, 0, 0, 0]
end

# Advance the reference and return the changes of its budget by the three stages, one in a column.
function follow!(known, species, dt, rng, coulomb_log, split, angle_law)
    (; g, shape) = known
    h = eltype(known.ne)(dt)
    collide!(dt) = collide_coulomb!(species, g, dt; COULOMB..., coulomb_log, angle_law, rng)
    if split === :field_then_coulomb
        step_espic!(known, species, h)
        collide!(h)
        return nothing
    end
    budgets = [budget(species, known.E, g)]
    note() = push!(budgets, budget(species, known.E, g))
    kick!() =
        foreach(species) do ps
            E = gather_vector!(map(zero, ps.v), known.E, ps, g, shape)
            foreach((v, e) -> v .+= h / 2 * ps.q / ps.m .* e, ps.v, E)
        end
    collide!(h / 2)
    note()
    kick!()
    foreach(ps -> foreach((x, v, L) -> x .= mod.(x .+ h .* v, L), ps.x, ps.v, g.L), species)
    init_espic!(known, species)
    kick!()
    note()
    collide!(h / 2)
    note()
    return stack(diff(budgets))
end

@testset "Every step follows the documented stages, $name" for name in keys(CASES)
    g, _, options, schema = CASES[name]
    split = get(options, :split, :field_then_coulomb)
    angle_law = get(options, :angle_law, :takizuka_abe)
    intervals = split === :field_then_coulomb ? (CAP, CAP) : (0.1, 0.05, 0.05)
    st, species = start(name)
    ions = plasma(g)
    known, rng, T = init_espic!(field_model(name, ions), ions), copy(options.rng), typeof(st.dt)
    miss(a, b) = maximum(map((a, b) -> maximum(abs, a .- b), a, b)) / 256eps(T)
    before, total = budget(species, st.inner.E, g), zeros(BigFloat, 4, 3)
    for dt in intervals
        work = follow!(known, ions, dt, rng, options.coulomb_log, split, angle_law)
        @test step!(st, species, dt) === st
        @test miss(st.inner.E, known.E) <= 1
        @test miss((st.inner.ne,), (known.ne,)) <= 1
        @test all(i -> miss(species[i].x, ions[i].x) <= 1, 1:2)
        @test all(i -> miss(species[i].v, ions[i].v) <= 1, 1:2)
        @test next(st.rng) == next(rng)
        name === :accounted || continue
        total += work
        source = electrostatic_diagnostics(st, species).source_accounting
        last, cumulative = (stack(map(flat, values(w))) for w in (source.last, source.cumulative))
        @test miss((last, cumulative), (work, total)) <= 1
        @test flat(source.initial) == before
        @test before + vec(sum(cumulative; dims = 2)) == budget(species, st.inner.E, g)
    end
    d = electrostatic_diagnostics(st, species)
    @test (d.split_policy, d.source_count) == (split, length(intervals))
    @test d.source_time == foldl(+, T.(intervals); init = zero(T))
    @test get(d, :source_last_dt, nothing) === (name === :lie ? nothing : T(0.05))
    @test haskey(d, :source_accounting) == (name === :accounted)
    @test H._checkpoint_state(st, species).schema == schema
    @test H._checkpoint_state(st, species).split_policy ==
          (lie = 1, synchronous = 2, accounted = 4)[name]
end

@testset "Without collisions the electrostatic model remains" begin
    st, species = started(:lie; coulomb_log = 0)
    ions = plasma(LINE)
    known = init_espic!(field_model(:lie, ions), ions)
    step_espic!(known, ions, CAP)
    actual, expected = contents(st.inner.E, st.inner.ne, species), contents(known.E, known.ne, ions)
    @test isempty(differences(actual, expected))
    @test next(st.rng) == next(CASES.lie[3].rng)

    # The synchronous map runs backwards when all velocities change their sign.
    st, species = start(:accounted; coulomb_log = 0)
    first_places, first_velocities = deepcopy.((map(ps -> ps.x, species), map(ps -> ps.v, species)))
    step!(st, species, 0.1)
    step!(st, species, 0.05)
    source = electrostatic_diagnostics(st, species).source_accounting
    @test all(iszero, flat(source.cumulative.opening_collision))
    @test all(iszero, flat(source.cumulative.closing_collision))
    @test !iszero(source.cumulative.verlet.energy)
    @test next(st.rng) == next(CASES.accounted[3].rng)
    foreach(ps -> foreach(v -> v .*= -1, ps.v), species)
    init!(st, species)
    @test electrostatic_diagnostics(st, species).source_accounting.last === nothing
    step!(st, species, 0.05)
    step!(st, species, 0.1)
    for (ps, x, v) in zip(species, first_places, first_velocities)
        @test all(map((a, b) -> maximum(abs, a - b) <= 256eps(), ps.x, x))
        @test all(map((a, b) -> maximum(abs, a + b) <= 256eps(), ps.v, v))
    end
end

const FAILING = (:lie, :accounted)
@testset "A step that fails late changes nothing, not even random draws, $name" for name in FAILING
    # Two electrons with opposite velocities are alone in the last cell. Collisions in the other
    # cells have drawn numbers when their relative velocity overflows.
    st, species = start(name)
    g = st.grid
    foreach(ps -> ps.x[1] .= g.dx[1] / 2 .+ 0.4 .* ps.x[1], species)
    electrons = species[1]
    for (d, x) in enumerate(electrons.x)
        x[1:2] .= g.L[d] - g.dx[d] / 2
    end
    foreach(v -> v[1:2] .= 0, electrons.v)
    electrons.v[3][1:2] .= (0.6, -0.6) .* floatmax()
    init!(st, species)
    check_rejected(() -> step!(st, species), "relative velocity exceeds", st, species)
end

@testset "A new start opens a new account" begin
    st, species = started(:accounted)
    init!(st, species)
    @test iszero(flat(electrostatic_diagnostics(st, species).source_accounting.cumulative[1]))
    step!(st, species, CAP / 2)
    # A file is written only if the intervals of the account add up to the clock.
    in_directory(path -> save_checkpoint(joinpath(path, "run"), st, species))
    @test st.source_time == st.dt / 2
end

@testset "Restart" begin
    match(name) = "collisional ES checkpoint $name must match the destination"
    also(; more...) = record -> merge(record, more)
    refused = [
        "unsupported collisional ES checkpoint schema" => put(2, :schema),
        "collision phase does not match" => put(:full_time, :collision_velocity_policy),
        "same Julia runtime" => put(v"1.0", :runtime, :julia),
        "must be an initialized completed boundary" => put(false, :initialized),
        match("dt") => put(raise, :dt),
        match("epsilon0") => put(raise, :epsilon0),
        match("weight_to_number") => put(raise, :weight_to_number),
        match("u_floor") => put(raise, :u_floor),
        match("angle law") => put(:exact_mean, :angle_law),
        match("Coulomb logarithms") => put(raise, :coulomb_log),
        "requires zero clock and timestep" => put(0, :source_count) ∘ put(zero, :source_time),
        "must include its previous positive interval" => put(x -> x / 2, :source_time),
        "carried half phase requires its fixed timestep" => put(x -> x / 2, :inner, :last_dt),
        "clock differs from its fixed step history" => put(x -> 2x, :source_time),
        "counts, charges and masses must match" => put(raise, :inner, :species, 1, :m),
        match("RNG algorithm") => put(MersenneTwister(1), :rng),
        "nonzero recurrence state" => put(Xoshiro(0, 0, 0, 0), :rng),
    ]
    check_restart(() -> start(:lie), step!; refused)
    refused = [
        "synchronous velocities require no leapfrog" =>
            put(true, :inner, :primed) ∘ put(raise, :inner, :last_dt),
        "last interval cannot reach its source clock" => put(x -> 2x, :source_time),
        "requires matching source accounting" => also(; source_accounting = nothing),
    ]
    check_restart(() -> start(:synchronous), step!; refused)

    # Repeated addition of the fixed dt rounds differently from 10dt.
    fixed, rows = start(:lie; coulomb_log = 0)
    for _ = 1:10
        step!(fixed, rows)
    end
    @test fixed.source_time == prevfloat(1.0)
    check_damage(
        (fixed, rows),
        "clock differs from its fixed step history" => put(1.0, :source_time),
    )
    # A positive opening can be lost to rounding when the next step is
    # much longer. Conversely, a final step below half the spacing of
    # earlier times cannot have advanced the source clock.
    variable, rows = started(:synchronous)
    step!(variable, rows, CAP / 2)
    h = variable.source_last_dt
    tiny = 2floatmin(typeof(h))
    @test tiny + h == h
    @test H._validate_collisional_espic_history(variable, h, 2, h, false, zero(h)) === nothing
    @test H._validate_collisional_espic_history(variable, 2tiny, 2, tiny, false, zero(h)) ===
          nothing
    @test_throws "last interval cannot reach" H._validate_collisional_espic_history(
        variable,
        tiny,
        2,
        tiny,
        false,
        zero(h),
    )
    check_damage(
        (variable, rows),
        "last interval cannot reach its source clock" => put(2.0f0^30, :source_time),
    )

    source(change, path...) = put(change, :source_accounting, path...)
    opening(change, path...) = source(change, :last, :opening, path...)
    refused = [
        "unsupported collisional ES accounting fields" => also(; more = 1),
        "accounting configuration differs" => source(-, :initial, :energy),
        "accounted duration run is invalid" => source(runs -> [runs; runs], :runs),
        "clock differs from its accounted intervals" => source(raise, :runs, 1, :dt),
        "does not reconcile with closing energy" => source(raise, :initial, :energy),
        "needs an accepted opening and work" => source(nothing, :last),
        "must equal its cumulative receipt" => source(raise, :last, :work, :verlet, :energy),
        "opening electric field must be finite" => opening(E -> NaN .* E, :electric, 1),
        "must preserve particle provenance" => opening(ids -> ids .+ 1, :species, 1, :id),
        "differ from replay" => opening(v -> v .+ 1, :species, 1, :v, 1),
    ]
    check_restart(() -> start(:accounted), step!; refused)
    check_damage(start(:accounted), "cannot carry source work" => source(1, :last))

    # Opposite changes to the two cumulative impulses cancel at the endpoint.
    st, species = started(:accounted)
    step!(st, species)
    third = Q(1) / 3
    add = put(x -> x + third, :opening_collision, :momentum, 1)
    subtract = put(x -> x - third, :closing_collision, :momentum, 1)
    damaged(work) = add(subtract(work))
    change = source(damaged, :cumulative)
    check_damage((st, species), "accounting configuration differs" => change)
    st.accounting.cumulative = damaged(st.accounting.cumulative)
    message = "work requires power-of-two denominators"
    @test_throws message electrostatic_diagnostics(st, species)
    @test_throws message step!(st, species, 0)
end

@testset "Accounted Verlet replays the recorded weight policy" begin
    grid, species, options = rare_recoil()
    inner = ElectrostaticPIC(grid, species; shape = CIC())
    st = CollisionalElectrostaticPIC(inner, species; options..., ACCOUNTED...)
    check_recoil_replay(st, species, "differ from replay")
end

@testset "The only collision channel contains a neutral species" begin
    species = plasma(BOX)
    neutral = deepcopy(last(species))
    neutral.q = 0
    push!(species, neutral)
    logs = zeros(3, 3)
    logs[1, 3] = logs[3, 1] = 1
    st, species = started(:accounted; species, coulomb_log = logs)
    step!(st, species)
    saved = H._checkpoint_state(st, species)
    work = saved.source_accounting.cumulative
    @test all(iszero, flat(work.opening_collision))
    @test all(iszero, flat(work.closing_collision))
    @test !iszero(work.verlet.energy)

    # The two invented impulses cancel, leaving the field step untouched.
    add = put(raise, :opening_collision, :momentum, 1)
    subtract = put(lower, :closing_collision, :momentum, 1)
    changed(old) = add(subtract(old))
    message = "inactive collisional ES cannot record collision work"
    check_damage((st, species), message => put(changed, :source_accounting, :cumulative))
    st.accounting.cumulative = changed(work)
    @test_throws message step!(st, species, 0)
    @test H._restore_checkpoint_state!(st, species, saved) === st
end

@testset "Refused models" begin
    ions = plasma(LINE)
    used = init_espic!(field_model(:lie, ions), ions)
    step_espic!(used, ions, CAP)
    with(; options...) = () -> build(:lie; options...)
    at(species = plasma(LINE); options...) =
        with(; species, inner = ElectrostaticPIC(LINE, species; options...))
    positive = "must be finite and positive"
    charged = plasma(LINE)
    charge = sum(ps -> ps.q * sum(ps.weight), charged[1:1])
    check_inputs(
        "unsupported collisional ES split policy" => with(; split = :lie),
        "requires the synchronous split" => with(; source_accounting = true),
        "requires zero background charge" =>
            at(charged[1:1]; background_charge = -charge / LINE.L[1]),
        "requires neutrality = :require" => at(; neutrality = :neutralize),
        "from an unprimed inner state" => with(; species = ions, inner = used),
        "dt $positive" => with(; dt = 0),
        "epsilon0 $positive" => with(; epsilon0 = 0),
        "weight_to_number $positive" => with(; weight_to_number = -1),
        "requires equal resolved epsilon0 and weight_to_number" => with(; epsilon0 = 1),
        "u_floor $positive" => with(; u_floor = 0),
        "angle_law must be" => with(; angle_law = :nanbu),
        "coulomb_log must be symmetric" => with(; coulomb_log = [1 2; 3 1]),
        "requires Xoshiro or MersenneTwister" => with(; rng = Random.default_rng()),
        "nonzero recurrence state" => with(; rng = Xoshiro(0, 0, 0, 0)),
        "matching the grid dimension and precision" =>
            with(; inner = field_model(:lie, ions), species = plasma(PLANE)),
        "requires ordinary Vector particle storage" => with(; species = map(viewed, ions)),
        "gradual underflow" => () -> without_subnormals(with()),
    )
end

@testset "Refused steps" begin
    st, species = started(:lie)
    for (message, operation) in (
        "requires its fixed dt" => () -> step!(st, species, CAP / 2),
        "requires nonnegative dt" => () -> step!(st, species, -CAP),
        "species count is fixed" => () -> step!(st, species[1:1]),
        "identities and order are fixed" => () -> step!(st, reverse(species)),
    )
        check_rejected(operation, message, st, species)
    end
    before = saved_state(st, species)
    @test step!(st, species, 0) === st
    @test isempty(differences(saved_state(st, species), before))

    st.busy[] = true
    archive = tempname()
    for operation in (
        () -> init!(st, species),
        () -> step!(st, species),
        () -> electrostatic_diagnostics(st, species),
        () -> save_checkpoint(archive, st, species),
        () -> load_checkpoint!(st, species, archive),
        () -> load_archive!(st, species, archive),
    )
        @test_throws "concurrent or reentrant" operation()
    end
    st.busy[] = false

    st, species = started(:synchronous)
    tiny = () -> step!(st, species, 1e-60)
    check_rejected(tiny, "must not underflow at grid precision", st, species)
    st.coulomb_log[1] = 9
    @test_throws "Coulomb logarithms are fixed" step!(st, species)

    # The particles gain energy that the ledger does not know.
    st, species = started(:accounted)
    species[1].v[1] .+= 1
    @test_throws "differs from its accounted energy or momentum" step!(st, species)

    @test_throws "initialize collisional ES before use" step!(build(:lie)...)
    grow!(ps) = foreach(a -> push!(a, a[1]), H._sce_particle_arrays(ps))
    for (message, change!) in (
        "particle counts are fixed" => (st, species) -> grow!(species[1]),
        "charges and masses are fixed" => (st, species) -> species[1].m = 3,
        "field must be finite" => (st, species) -> st.inner.E[1][2] = NaN,
    )
        st, species = started(:lie)
        change!(st, species)
        @test_throws message step!(st, species)
    end
end

include("support/source_duration.jl")
