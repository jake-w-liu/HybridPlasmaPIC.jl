# Kinetic ions that collide and move with fluid electrons.
using HybridPlasmaPIC, Test, Main.TestSupport
include("support/collisional_hybrid.jl")
include("../models/support/saved_states.jl")
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const LINE, PLANE = FourierGrid((6,), (3.0,)), FourierGrid((4, 3), (2.0f0, 1.8f0))
const ISOTHERMAL, HEATED = IsothermalElectrons(0.3), TransportElectrons(7 / 5)
const TENSOR = CGLElectrons(0.1, 0.3, 1, 1)
const LOSSES = (; η = 0.02, ηH = 0.001)
const CAP = 0.1
# The number at the end identifies the format of the files in the guide.
const CASES = (
    fixed = (LINE, ISOTHERMAL, NGP(), (;), (; rng = Xoshiro(5), coulomb_log = 1.5), 1),
    tensor = (LINE, TENSOR, CIC(), (;), (; rng = Xoshiro(6), coulomb_log = LOGARITHMS), 4),
    two_sided = (
        PLANE,
        HEATED,
        PCS(),
        LOSSES,
        (;
            TWO_SIDED...,
            rng = MersenneTwister(7),
            coulomb_log = LOGARITHMS,
            angle_law = :exact_mean,
        ),
        6,
    ),
)

function model(name; closure = CASES[name][2], physics = CASES[name][4])
    grid, _, shape, _ = CASES[name]
    return hybrid(grid, closure, shape; physics...)
end
"Return a model that has not started, and its ions."
function build(name; inner = model(name), species = gas(inner.g), options...)
    st = CollisionalHybridStepper(
        inner,
        species;
        dt = CAP,
        COULOMB...,
        CASES[name][5]...,
        options...,
    )
    return st, species
end
function start(name; options...)
    st, species = build(name; options...)
    return init!(st, species), species
end
advance!(st, species, dt = CAP) = step!(st, species, dt; NB = 2)
function started(name; options...)
    st, species = start(name; options...)
    return advance!(st, species), species
end

@testset "Every step follows the documented stages, $name" for name in keys(CASES)
    _, _, _, _, options, schema = CASES[name]
    two_sided, rng, total = name === :two_sided, copy(options.rng), zeros(BigFloat, 2)
    split = get(options, :split, :field_then_coulomb)
    angle_law = get(options, :angle_law, :takizuka_abe)
    st, species = start(name)
    known, ions = model(name), gas(st.grid)
    init!(known, ions)
    for dt in (two_sided ? (0.1, 0.05, 0.05) : (CAP, CAP))
        work = follow!(known, ions, dt, rng, options.coulomb_log; NB = 2, split, angle_law)
        @test advance!(st, species, dt) === st
        @test all(<=(1), errors(st.inner, species, known, ions))
        @test next(st.rng) == next(rng)
        two_sided || continue
        total += work[1:2] + work[3:4]
        policy, receipts... = values(H.collisional_hybrid_collision_work(st, species))
        @test policy == split
        @test maximum(abs, collect(receipts) .- [work; total]) <= 256eps(st.dt) * totals(species)[1]
    end
    @test (st.source_time, st.source_count) == (known.time[], known.step[])
    @test H._checkpoint_state(st, species).schema == schema
end

@testset "Fixed source and field clocks replay the accepted additions" begin
    st, species = start(:fixed)
    for _ = 1:6
        advance!(st, species)
    end
    # Six additions give 0.6. Multiplication gives the next larger Float64.
    @test st.inner.time[] == st.source_time == 0.6
    before = saved_state(st, species)
    for (time, count) in ((6CAP, 6), (0.6, 7))
        st.inner.time[] = st.source_time = time
        st.inner.step[] = st.source_count = count
        @test_throws "fixed collisional source clock differs from replay" advance!(st, species)
        @test st.inner.time[] == st.source_time == time
        @test st.inner.step[] == st.source_count == count
        st.inner.time[] = st.source_time = 0.6
        st.inner.step[] = st.source_count = 6
        @test isempty(differences(saved_state(st, species), before))
    end
    advance!(st, species)
    @test st.inner.time[] == st.source_time == 0.7
end

@testset "The clocks of unequal intervals" begin
    st, species = start(:two_sided)
    @test H.collisional_hybrid_phase(st, species) === nothing
    a, b = 0.1f0, 0.05f0
    advance!(st, species, a)
    phase = H.collisional_hybrid_phase(st, species)
    @test (phase.incoming_velocity_time, phase.outgoing_velocity_time) == (0, Q(a) / 2)
    @test (phase.backward_prime, phase.field_kick) == (a / 2, a)
    advance!(st, species, b)
    @test H.collisional_hybrid_phase(st, species) == (;
        step = 2,
        opening = a,
        closing = a + b,
        previous_dt = a,
        dt = b,
        source_opening = Q(a),
        source_closing = Q(a) + Q(b),
        incoming_velocity_time = Q(a) / 2,
        outgoing_velocity_time = Q(a) + Q(b) / 2,
        backward_prime = 0,
        field_kick = (a + b) / 2,
    )

    # A new start opens a new account.
    init!(st, species)
    @test H.collisional_hybrid_phase(st, species) === nothing
    @test all(iszero, Base.tail(values(H.collisional_hybrid_collision_work(st, species))))
    advance!(st, species, b)
    phase = H.collisional_hybrid_phase(st, species)
    @test (phase.step, phase.source_opening, phase.source_closing) == (1, 0, b)
end

const DIRECT = (; TWO_SIDED..., split = :coulomb_boris_coulomb)
const JOINED = (; TWO_SIDED..., split = :coulomb_joined_boris_coulomb)

@testset "Boris opening and subsequent kicks, $(options.split)" for options in (DIRECT, JOINED)
    st, species = start(:fixed; options...)
    # Rebuild each opening from its own initial particles and RNG. The reference
    # solves a dense three-by-three system for each kick (support/collisions.jl).
    for dt in (CAP, CAP / 4, CAP)
        known, ions = model(:fixed), deepcopy(species)
        init!(known, ions)
        foreach(copyto!, known.fields.B, st.inner.fields.B)
        foreach(copyto!, known.fields.E, st.inner.fields.E)
        shift!(ps, h) = kick!(ps, known.fields.E, known.fields.B, LINE, known.shape, h)
        previous = st.inner.last_dt[]
        before = totals(ions)[1]
        foreach(ps -> shift!(ps, previous / 2), ions)
        incoming = totals(ions)[1]
        collide_coulomb!(
            ions,
            LINE,
            dt / 2;
            COULOMB...,
            coulomb_log = st.coulomb_log,
            rng = copy(st.rng),
        )
        renew!(known, ions, 0)
        back = deepcopy(ions)
        foreach(ps -> shift!(ps, -previous / 2), back)
        synchronous = totals(ions)[1] - incoming
        carried = totals(back)[1] - before
        # Only the first interval of the joined method starts at integer time.
        direct = options == DIRECT || iszero(previous)
        kick = direct ? dt / 2 : (previous + dt) / 2
        direct || (ions = back)
        foreach(ps -> shift!(ps, kick), ions)
        advance!(st, species, dt)
        phase = H.collisional_hybrid_phase(st, species)
        @test (phase.backward_prime, phase.field_kick) == (0, kick)
        receipt = H.collisional_hybrid_collision_work(st, species)
        @test receipt.split_policy == options.split
        @test abs(receipt.last_initial_synchronous - synchronous) <= 256eps() * before
        @test abs(receipt.last_initial_carried - carried) <= 256eps() * before
        for (ps, expected) in zip(species, ions)
            # The closing scatter has no effect on the positions.
            x = mod.(expected.x[1] .+ dt .* expected.v[1], LINE.L[1])
            @test maximum(abs, x - ps.x[1]) <= 256eps() * LINE.L[1]
        end
    end
    check_damage(
        (st, species),
        "power-of-two denominators" => put(big(1) // 3, :cumulative_work, 1),
    )
    refused = [
        "its declared schema and source split" =>
            put(:field_interval_two_sided_synchronized_v2, :source_interval_policy),
        "split policy differs" => put(:coulomb_field_coulomb, :split_policy),
        "differs from replay" => put(raise, :last_source_interval, :field_kick),
    ]
    check_restart(() -> start(:fixed; options...), advance!; refused)
end

@testset "Restore the initial half kick over a later joined interval" begin
    st, species = start(:two_sided; JOINED...)
    advance!(st, species, 0)
    @test H.collisional_hybrid_phase(st, species) === nothing
    advance!(st, species)
    first = deepcopy(H._checkpoint_state(st, species))
    @test first.source_interval_policy == :field_interval_initial_half_kick_joined_v1
    @test first.last_source_interval.field_kick == Float32(CAP) / 2
    advance!(st, species, CAP / 2)
    second = saved_state(st, species)
    @test H.collisional_hybrid_phase(st, species).field_kick == Float32(CAP) * 3 / 4
    H._restore_checkpoint_state!(st, species, first)
    advance!(st, species, CAP / 2)
    @test isempty(differences(saved_state(st, species), second))
    for other in (DIRECT, TWO_SIDED)
        model, ions = start(:two_sided; other...)
        check_rejected(
            () -> H._restore_checkpoint_state!(model, ions, first),
            "its declared schema and source split",
            model,
            ions,
        )
    end
end

@testset "Boris openings without partners, $(options.split)" for options in (DIRECT, JOINED)
    # One marker of each species in every cell, with only self collisions enabled.
    # Opposite streams stay on the same NGP nodes, so the current and E vanish.
    inner = model(:fixed)
    foreach(fill!, inner.fields.B, (0, 0, 1))
    speeds = (-0.25, 0.25)
    ions = map(collect(speeds)) do speed
        ps = ParticleSet{1,Float64}(LINE.n[1])
        ps.x[1] .= (eachindex(ps.weight) .- 0.75) .* LINE.dx[1]
        fill!(ps.v[1], speed)
        ps
    end
    st, species = start(:fixed; inner, species = ions, options..., coulomb_log = [1 0; 0 1])
    initial = next(st.rng)
    # With q/m and Bz both one, a Boris half kick turns by -2 atan(h/4).
    turn(h) = 2atan(h / 4)
    previous = rotation = 0.0
    for h in (CAP, CAP / 2)
        advance!(st, species, h)
        rotation += options == DIRECT ? turn(previous) + turn(h) : turn(previous + h)
        for (ps, speed) in zip(species, speeds)
            # At most three rotations plus the trigonometric evaluation.
            v = complex.(ps.v[1], ps.v[2])
            @test maximum(abs, v .- speed * cis(-rotation)) <= 64eps() * abs(speed)
        end
        work = H.collisional_hybrid_collision_work(st, species)
        @test all(iszero, Base.tail(values(work)))
        @test next(st.rng) == initial
        previous = h
    end
end

@testset "Without collisions the plain hybrid model remains" begin
    for options in ((;), TWO_SIDED, DIRECT, JOINED)
        st, species = start(:fixed; coulomb_log = 0, options...)
        known, ions = model(:fixed), gas(LINE)
        init!(known, ions)
        for _ = 1:2
            advance!(st, species)
            advance!(known, ions)
            isempty(options) && continue
            phase = H.collisional_hybrid_phase(st, species)
            @test phase.field_kick == CAP
            @test phase.backward_prime == (phase.step == 1 ? CAP / 2 : 0)
            @test all(iszero, Base.tail(values(H.collisional_hybrid_collision_work(st, species))))
        end
        @test isempty(differences(contents(st.inner.fields, species), contents(known.fields, ions)))
        @test next(st.rng) == next(CASES.fixed[5].rng)
    end
end

@testset "The collision stream has an independent backup, $name" for name in keys(CASES)
    st, species = start(name)
    before = saved_state(st, species)
    backup = st.transaction.rng
    st.transaction.rng = st.rng
    @test_throws "live and candidate RNGs must be independent" advance!(st, species)
    st.transaction.rng = backup
    @test isempty(differences(saved_state(st, species), before))
    if backup isa MersenneTwister
        cache = backup.vals
        backup.vals = st.rng.vals
        @test_throws "RNG recurrence and caches must be independent" advance!(st, species)
        backup.vals = cache
        @test isempty(differences(saved_state(st, species), before))
    end
    advance!(st, species)
    @test isempty(differences(saved_state(st, species), saved_state(started(name)...)))
end

@testset "Rollback keeps each particle and field component separate, $name" for name in keys(CASES)
    st, species = start(name)
    before = saved_state(st, species)
    w = st.transaction
    v, n = w.v, w.fields.n
    for other in (v[2], w.x[1], st.inner.Ep[1])
        w.v = (other, v[2], v[3])
        @test_throws ArgumentError advance!(st, species)
        w.v = v
        @test isempty(differences(saved_state(st, species), before))
    end
    for other in (w.fields.pe, st.inner.fields.n, st.inner.k1[1])
        w.fields.n = other
        @test_throws ArgumentError advance!(st, species)
        w.fields.n = n
        @test isempty(differences(saved_state(st, species), before))
    end
    w.v = (v[1], v[2], similar(v[3], length(v[3]) - 1))
    @test_throws DimensionMismatch init!(st, species)
    w.v = v
    advance!(st, species)
    @test isempty(differences(saved_state(st, species), saved_state(started(name)...)))
end

@testset "Both collision halves keep their own staging buffers" begin
    function prepare(n = 6, rng = Xoshiro(5))
        # One marker per cell lets grid and particle vectors have the same length.
        group = map([(1, 1), (2, 4)]) do (q, m)
            ps = ParticleSet{1,Float64}(n; q, m)
            ps.x[1] .= ((1:n) .- 0.5) .* (3 / n)
            fill!(ps.v[2], q == 1 ? 0.05 : -0.05)
            fill!(ps.weight, 3 / n)
            ps
        end
        state, group = start(:fixed; species = group, rng, DIRECT...)
        advance!(state, group, CAP)
        return state, group
    end
    st, ions = prepare()
    record = deepcopy(H._checkpoint_state(st, ions))
    before = saved_state(st, ions)
    inner, cells = st.inner, st.workspace.populations
    cell = first(cells)
    function refused()
        @test_throws ArgumentError advance!(st, ions, CAP / 2)
        @test_throws ArgumentError init!(st, ions)
        @test_throws ArgumentError H._restore_checkpoint_state!(st, ions, record)
    end
    # Bx is constant in one dimension. Writing a scattered velocity into
    # its storage changes that field even when the curl has no x component.
    for a in (inner.fields.B[1], st.phase_work[1], inner.Ep[1], st.grid.kfull[1])
        v = (a, cell.velocity[2], cell.velocity[3])
        cells[1] = typeof(cell)(v, cell.cell, cell.index, cell.offset, cell.cursor)
        refused()
        cells[1] = cell
        @test isempty(differences(saved_state(st, ions), before))
    end
    cells[1] = typeof(cell)(cell.velocity, cell.cell, cell.index, cell.offset, st.grid.midx[1])
    refused()
    cells[1] = cell
    k1 = inner.k1
    inner.k1 = inner.fields.B
    refused()
    inner.k1 = first(ions).v
    refused()
    inner.k1 = k1
    v = first(ions).v
    first(ions).v = (st.grid.kvec[1], v[2], v[3])
    refused()
    first(ions).v = v
    @test isempty(differences(saved_state(st, ions), before))
    expected, other = prepare()
    advance!(expected, other, CAP / 2)
    advance!(st, ions, CAP / 2)
    @test isempty(differences(saved_state(st, ions), saved_state(expected, other)))

    # Each stream has exactly as many Float64 cache entries as there are ions.
    mt() = prepare(length(MersenneTwister(7).vals) ÷ 2, MersenneTwister(7))
    model, markers = mt()
    saved = saved_state(model, markers)
    for stream in (model.rng, model.transaction.rng), a in (model.phase_work[1], model.inner.Ep[1])
        cache = stream.vals
        stream.vals = copyto!(a, cache)
        @test_throws ArgumentError advance!(model, markers, CAP / 2)
        stream.vals = cache
        @test isempty(differences(saved_state(model, markers), saved))
    end
    reference, particles = mt()
    advance!(reference, particles, CAP / 2)
    advance!(model, markers, CAP / 2)
    @test isempty(differences(saved_state(model, markers), saved_state(reference, particles)))
end

@testset "Separate rollback for each species' friction, $physics" for physics in (
    LOSSES,
    (; resistivity = 0.001),
)
    function setup()
        st, species = start(:two_sided; inner = model(:two_sided; physics))
        advance!(st, species, 0.01)
        return st, species
    end
    st, species = setup()
    record = deepcopy(H._checkpoint_state(st, species))
    advance!(st, species, 0.005)
    H._restore_checkpoint_state!(st, species, record)
    before = saved_state(st, species)
    w, f = st.transaction, st.inner.friction
    owned = w.recoil[1]
    for other in (w.recoil[2], f.recoil[2], f.saved[1], w.fields.B, w.Eforce)
        w.recoil[1] = other
        @test_throws "rollback" init!(st, species)
        @test_throws "rollback" advance!(st, species, 0.005)
        @test_throws "rollback" H._restore_checkpoint_state!(st, species, record)
        w.recoil[1] = owned
        @test isempty(differences(saved_state(st, species), before))
    end
    if !isempty(w.resistivity)
        value = w.resistivity
        w.resistivity = w.fields.n
        @test_throws "rollback" init!(st, species)
        w.resistivity = value
    else
        field = w.friction_field
        w.friction_field = w.fields.B
        @test_throws "rollback" init!(st, species)
        w.friction_field = field
    end
    @test isempty(differences(saved_state(st, species), before))
    expected, ions = setup()
    advance!(expected, ions, 0.005)
    advance!(st, species, 0.005)
    @test isempty(differences(saved_state(st, species), saved_state(expected, ions)))
end

@testset "A grid-sized marker array cannot back up the force or friction" begin
    inner = hybrid(LINE, HEATED, NGP(); LOSSES...)
    ions = map([(1, 1), (2, 4)]) do (q, m)
        ps = ParticleSet{1,Float64}(3; q, m)
        ps.x[1] .= (0:2) .+ (q - 1) / 2
        fill!(ps.v[1], q == 1 ? 0.05 : -0.05)
        fill!(ps.weight, 0.5)
        ps
    end
    st, species = start(:two_sided; inner, species = ions)
    advance!(st, species, 1 / 1024)
    # The midpoint of the next drift would leave a node below the density floor.
    species[1].v[1][1] = 10
    w = st.transaction
    force, velocity, recoil = w.Eforce, w.v, w.recoil[1]
    before = saved_state(st, species)
    w.Eforce = st.phase_work
    @test_throws "rollback" advance!(st, species, 0.05)
    w.Eforce = inner.friction.recoil[1]
    @test_throws "rollback" advance!(st, species, 0.05)
    w.Eforce = force
    w.recoil[1] = w.v
    @test_throws "rollback" advance!(st, species, 0.05)
    w.recoil[1] = recoil
    w.v = inner.friction.recoil[2]
    @test_throws "rollback" advance!(st, species, 0.05)
    w.v = velocity
    @test_throws "midpoint density" advance!(st, species, 0.05)
    @test isempty(differences(saved_state(st, species), before))
end

@testset "A step that fails late changes nothing, not even the random numbers" begin
    # Two protons with opposite velocities along the magnetic field are alone in the last cell.
    # Collisions in the other cells have drawn numbers when their relative velocity overflows.
    st, species = started(:fixed)
    protons = species[1]
    inside = findall(>=(2.5), protons.x[1])
    protons.weight[inside] .= 0
    pair = inside[1:2]
    protons.weight[pair] .= 0.1
    protons.x[1][pair] .= 2.75
    protons.v[1][pair] .= 0
    protons.v[3][pair] .= (0.6, -0.6) .* floatmax()
    foreach(b -> fill!(b, 0), st.inner.fields.B[1:2])
    failure = "relative velocity exceeds numeric range"
    check_rejected(() -> advance!(st, species), failure, st, species)

    # Both Boris openings draw for the first pair before the last pair fails.
    # Restore only the input changes, then retry against an uninterrupted run.
    for options in (DIRECT, JOINED)
        st, species = start(:fixed; options...)
        protons = species[1]
        original = deepcopy(protons)
        fill!(protons.weight, 0)
        protons.weight[1:4] .= 0.1
        protons.x[1][1:2] .= LINE.dx[1] / 2
        protons.x[1][3:4] .= LINE.L[1] - LINE.dx[1] / 2
        protons.v[3][3:4] .= (0.6, -0.6) .* floatmax()
        check_rejected(() -> advance!(st, species), failure, st, species)
        copyto!(protons.weight, original.weight)
        copyto!(protons.x[1], original.x[1])
        copyto!(protons.v[3], original.v[3])
        advance!(st, species)
        expected = started(:fixed; options...)
        @test isempty(differences(saved_state(st, species), saved_state(expected...)))
    end

    st, species = started(:two_sided)
    foreach(ps -> fill!(ps.weight, 0), species)
    check_rejected(() -> init!(st, species), "at least nfloor", st, species)

    # All ions fly to one place, half a period from the lowest density. That density then drops
    # below the floor in the middle of the step, after collisions have changed the friction.
    lowest, cell = findmin(start(:two_sided)[1].inner.fields.n)
    inner = model(:two_sided; physics = (; LOSSES..., nfloor = 0.8 * lowest))
    st, species = started(:two_sided; inner)
    period = PLANE.L[1]
    target = (cell[1] - 1) * PLANE.dx[1] + period / 2
    foreach(ps -> ps.v[1] .= rem.(target .- ps.x[1], period, RoundNearest) ./ CAP, species)
    check_rejected(() -> advance!(st, species), "midpoint density", st, species)
end

@testset "Restart" begin
    also(; more...) = record -> merge(record, more)
    match(name) = "collisional checkpoint $name must match the destination"
    refused = [
        "unsupported collisional checkpoint schema" => put(2, :schema),
        "same Julia runtime" => put(v"1.0", :runtime, :julia),
        "must be an initialized completed boundary" => put(false, :initialized),
        match("model and shape") => put(raise, :inner, :model, :nfloor),
        match("dt") => put(raise, :dt),
        match("epsilon0") => put(raise, :epsilon0),
        match("weight_to_number") => put(raise, :weight_to_number),
        match("u_floor") => put(raise, :u_floor),
        match("angle law") => put(:exact_mean, :angle_law),
        match("Coulomb logarithms") => put(raise, :coulomb_log),
        "source ledger must match" => put(raise, :source_count),
        "inconsistent timestep history" => put(x -> x / 2, :inner, :last_dt),
        "fixed collisional checkpoint clock differs from replay" =>
            s -> put(raise, :source_count)(put(raise, :inner, :step)(s)),
        "species count must match" => put(rows -> rows[1:1], :inner, :species),
        "counts, charges and masses must match" => put(raise, :inner, :species, 1, :m),
        "checkpoint fields must be finite" => put(n -> NaN .* n, :fields, :n),
        "inner and public fields disagree" => put(E -> 2E, :fields, :E, 1),
        "floor count must be nonnegative" => put(-1, :floor_count),
        match("RNG algorithm") => put(MersenneTwister(1), :rng),
        "nonzero recurrence state" => put(Xoshiro(0, 0, 0, 0), :rng),
        "cannot carry variable interval fields" => also(; source_elapsed = 0),
        "cannot carry two-sided split fields" => also(; split_policy = DIRECT.split),
        "cannot carry two-sided split fields" => also(; last_initial_work = (Q(1), Q(1))),
        "cannot carry CGL schema fields" => also(; cgl_policy_version = 1),
        "cannot carry thermal schema fields" => also(; electron_ion = nothing),
    ]
    check_restart(() -> start(:fixed), advance!; refused)
    refused = [
        "invalid field inventory" => record -> Base.structdiff(record, (; split_policy = 0)),
        "its declared schema and source split" => put(5, :schema),
        "inner and public pressure disagree" => put(pe -> 2pe, :fields, :pe),
        "friction and public density disagree" => put(n -> 2n, :fields, :n),
        "friction and public current disagree" => put(a -> a .+ 1, :fields, :J, 1),
        "interval layout differs" => put([1.0], :source_runs),
        "interval run is invalid" => put(runs -> [runs; runs], :source_runs),
        "differs from replay" => put(raise, :source_elapsed),
        "split policy differs" => put(:field_then_coulomb, :split_policy),
        "two finite exact values" => put(big(1) // 0, :cumulative_work, 1),
        "first-step work is inconsistent" => put(raise, :last_initial_work, 1),
    ]
    check_restart(() -> start(:two_sided), advance!; refused)
    check_damage(
        start(:two_sided),
        "unadvanced variable collisional checkpoint" => put(raise, :source_elapsed),
        "requires an accepted two-sided step" => put(raise, :cumulative_work, 1),
    )
    refused = [
        "invalid field inventory" => also(; more = 1),
        "requires checkpoint schema 4" => put(1, :schema),
        "force policy must match" => put(2, :cgl_policy_version),
    ]
    check_restart(() -> start(:tensor), advance!; refused)
end

@testset "A model is bound to its closure" begin
    mass, along = (; electron_mass = 0.1), (; κ_parallel = 0.2, κ_perpendicular = 0.1)
    wide(κ) = ConductingElectrons(big(5) / 3; κ = big(κ))
    closures = [
        ISOTHERMAL => IsothermalElectrons(0.4),
        EvolvingElectrons(1.5) => EvolvingElectrons(1.6),
        wide(0.07) => wide(nextfloat(0.07)),
        FieldAlignedConductingElectrons(; along...) =>
            FieldAlignedConductingElectrons(; along..., κ_perpendicular = 0),
        FluxLimitedConductingElectrons(; mass..., kappa = 0.1) =>
            FluxLimitedConductingElectrons(; mass..., kappa = 0.1, alpha = 0.3),
        FieldAlignedFluxLimitedConductingElectrons(; mass..., along...) =>
            FieldAlignedFluxLimitedConductingElectrons(; mass..., along..., alpha = 0.3),
        FieldAlignedSpitzerConductingElectrons(; mass..., along...) =>
            FieldAlignedSpitzerConductingElectrons(; mass..., along..., reference_temperature = 2),
        TENSOR => CGLElectrons(0.1, 0.4, 1, 1),
    ]
    for (closure, other) in closures
        same(c) = H._collisional_model_matches(HybridModel(closure), HybridModel(c))
        @testset let kind = nameof(typeof(closure))
            @test same(deepcopy(closure))
            @test !same(other)
        end
    end
end

@testset "Refused models" begin
    worn = MersenneTwister(1)
    rand(worn)
    worn.vals[end] = NaN
    used = model(:fixed)
    ions = gas(LINE)
    step!(init!(used, ions), ions, CAP)
    face = FaceFluxLimitedConductingElectrons(; kappa = 0.1, electron_mass = 0.1)
    polytropic = PolytropicElectrons(1, 1, 5 / 3)
    with(; options...) = () -> build(:fixed; options...)
    at(; options...) = with(; inner = model(:fixed; options...))
    positive = "must be finite and positive"
    check_inputs(
        "unsupported collisional hybrid split policy" => with(; split = :lie),
        "requires variable_intervals=true" => with(; split = :coulomb_field_coulomb),
        "excludes electron-ion exchange" => with(; TWO_SIDED..., electron_ion = 1),
        "nothing or ElectronIonThermalExchange" => with(; electron_ion = 1),
        "requires a standalone HybridStepper" => at(; closure = face),
        "requires isothermal, evolving-pressure" => at(; closure = polytropic),
        "require η = ηH = de2 = 0" => at(; physics = LOSSES),
        "from an unadvanced inner stepper" => with(; inner = used),
        "collisional dt $positive" => with(; dt = 0),
        "epsilon0 $positive" => with(; epsilon0 = 0),
        "weight_to_number $positive" => with(; weight_to_number = -1),
        "u_floor $positive" => with(; u_floor = 0),
        "angle_law must be" => with(; angle_law = :nanbu),
        "coulomb_log must be symmetric" => with(; coulomb_log = [1 2; 3 1]),
        "requires Xoshiro or MersenneTwister" => with(; rng = Random.default_rng()),
        "nonzero recurrence state" => with(; rng = Xoshiro(0, 0, 0, 0)),
        "invalid live Float64 cache" => with(; rng = worn),
        "match grid dimension and precision" => with(; species = gas(PLANE)),
        "require standard Vector storage" => with(; species = map(viewed, gas(LINE))),
        "requires dt = 0 or |dt| >=" => with(; variable_intervals = true, dt = floatmin()),
        "before conversion" => with(; dt = prevfloat(BigFloat(2floatmin()))),
        "before conversion" =>
            with(; variable_intervals = true, dt = prevfloat(BigFloat(2floatmin()))),
        "gradual underflow" => () -> without_subnormals(with(; variable_intervals = true)),
    )
end

@testset "Refused steps" begin
    st, species = started(:fixed)
    for (message, operation) in (
        "requires NB >= 1" => () -> step!(st, species, CAP; NB = 0),
        "requires its fixed dt" => () -> advance!(st, species, CAP / 2),
        "species count is fixed" => () -> advance!(st, species[1:1]),
        "identities and order are fixed" => () -> advance!(st, reverse(species)),
        "require variable_intervals=true" => () -> H.collisional_hybrid_phase(st, species),
        "requires split=:coulomb_field_coulomb" =>
            () -> H.collisional_hybrid_collision_work(st, species),
        "require an enabled thermal" => () -> electron_ion_exchange_diagnostics(st, species),
    )
        check_rejected(operation, message, st, species)
    end
    before = saved_state(st, species)
    @test advance!(st, species, 0) === st
    @test isempty(differences(saved_state(st, species), before))

    st.busy[] = true
    archive = tempname()
    for operation in (
        () -> init!(st, species),
        () -> advance!(st, species),
        () -> H.collisional_hybrid_phase(st, species),
        () -> H.collisional_hybrid_collision_work(st, species),
        () -> electron_ion_exchange_diagnostics(st, species),
        () -> save_checkpoint(archive, st, species),
        () -> load_checkpoint!(st, species, archive),
        () -> load_archive!(st, species, archive),
    )
        @test_throws "concurrent or reentrant" operation()
    end
    st.busy[] = false

    st, species = started(:two_sided)
    tiny = () -> advance!(st, species, 1e-60)
    check_rejected(tiny, "must not underflow at grid precision", st, species)
    for report in (H.collisional_hybrid_phase, H.collisional_hybrid_collision_work)
        @test_throws "identities and order are fixed" report(st, reverse(species))
    end
    st.coulomb_log[1] = 9
    @test_throws "Coulomb logarithms are fixed" advance!(st, species)

    @test_throws "initialize collisional stepping" advance!(build(:fixed)...)
    for (message, change!) in (
        "does not match the field clock" => (st, species) -> advance!(st.inner, species),
        "counts, charges and masses are fixed" => (st, species) -> species[1].q = 3,
        "collisional field" => (st, species) -> st.inner.fields.E[1][2] = NaN,
        "floor count must be nonnegative" => (st, species) -> st.inner.fields.floor_count[] = -1,
        "must have independent storage" => (st, species) -> st.inner.fields.n = st.inner.fields.pe,
    )
        st, species = started(:fixed)
        change!(st, species)
        @test_throws message advance!(st, species)
    end
end
