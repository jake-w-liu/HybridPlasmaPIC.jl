# Locks, checkpoints, rejected steps and invalid input of the models with charges on nodes.
using HybridPlasmaPIC, Serialization, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/planar_ngp.jl")
include("support/saved_states.jl")
include("support/watched_species.jl")

pair(; options...) = init!(stepper(charged_pair(); mobile = [true, false], options...))
restore(st, state, species = st.species) = H._restore_planar_ngp_checkpoint!(st, species, state)
# The same species with other indices.
shifted(list) = view([first(list); list], Base.IdentityUnitRange(2:length(list)+1))

@testset "An operation locks the model, and a locked model refuses all of them" begin
    st = init!(calendar())
    list = Watched(st.species, st, Bool[])
    step!(st, list, 1 / 2)
    @test !isempty(list.locked) && all(list.locked)
    empty!(list.locked)
    @test electromagnetic_diagnostics(st, list) == electromagnetic_diagnostics(st)
    @test length(list.locked) == length(st.species) && all(list.locked)
    in_directory() do directory
        raw, archive = joinpath(directory, "raw"), joinpath(directory, "archive")
        for operate in (
            electromagnetic_diagnostics,
            (st, sets) -> charge_conservation_residual(st),
            (st, sets) -> set_empic1d_schedule!(st; event_budget = 32),
            (st, sets) -> save_checkpoint(raw, st, sets),
            (st, sets) -> load_checkpoint!(st, sets, raw),
            (st, sets) -> archive_run(archive, st, sets; rng_seed = 1),
            (st, sets) -> load_archive!(st, sets, archive),
            (st, sets) -> step!(st, sets, 0),
            init!,
        )
            operate(st, st.species)
            @test !st.busy[]
            st.busy[] = true
            @test_throws "already has an active operation" operate(st, st.species)
            st.busy[] = false
        end
    end
end

now(value, path...) = put(value, :state, :current, path...)
remark(x) = (; x..., remark = 1)
const PLAIN = [
    "missing required fields" => state -> Base.structdiff(state, (; geometry = 0)),
    "schema, grid or configuration differs" => put(2, :schema_version),
    "checkpoint phase layout differs" => put(nothing, :state),
    "checkpoint phase layout differs" => put(remark, :state),
    "boundary layout differs" => now(remark),
    "clock layout differs" => now(1.0, :clock, :next_h),
    "timestep history is inconsistent" => now(1.0, :clock, :last_sub_dt),
    "work layout differs" => now(0, :work, :work_used),
    "cost layout differs" => now(-1, :costs, :trials),
    "localization costs differ" => now(-1, :localization, :evaluations),
    "counts or charge/mass differ" => now(2.0, :species, 1, :m),
    "canonical node owners" => now(([2, 4], [1]), :owners),
    "range charge or mean current differs" => now(raise, :fields, :Jx, 1),
    "field constraint differs" => now(x -> x + 9, :fields, :Ex, 1),
    "measured energy or defect differs" => now(Q(3), :initial_energy),
    "requires advancing exact clocks" => now(Q(0), :clock, :elapsed),
    "requires advancing exact clocks" => now(Q(0), :clock, :source_time),
    "requires its previous macro boundary" => put(nothing, :state, :previous),
    "numeric receipt is nonfinite" => put(NaN, :state, :report, :requested),
    "replay macro duration differs" => put(0.0, :state, :report, :requested),
    "differs from exact macro replay" => put(9, :state, :report, :attempts),
]
const RETIMED = [
    "retimed checkpoint witnesses differ" => put(nothing, :state, :retiming, :pending),
    "nominal proposal is not represented" => put((1, 1), :state, :retiming, :future, :interval),
    "lacks its historical nominal proposal" => put(nothing, :state, :retiming, :admission),
    "nominal calendar rows differ" => now((last = Q[0], next = Q[1]), :calendar),
    "phase differs from its pending interval" => now(x -> x - 1 // 8, :calendar, :last, 1),
]
const SAMPLED = [
    "deadlines must lie on their exact quantum" =>
        now(rows -> map(times -> times .+ 1 // 64, rows), :calendar),
]

function retime!(st)
    step!(st, 1 / 8)
    return step!(set_empic1d_schedule!(st; species_dt = [1 / 4, 1 / 4]), 1 / 2)
end
# The table in docs/EMPIC_COUPLED_ERROR_CONTROL.md lists the number and the policy of each
# schema. In two of the runs all intervals have the same length.
const EQUAL = (; error_control = control(; h_min = 1 / 2))
const RECOVERY = (; control()..., event_growth = :recover_horizon_v1)
const FIXED_RECOVERY = (; EQUAL.error_control..., event_growth = :recover_horizon_v1)
const SCHEMAS = (
    (1, "", () -> pair(; EQUAL...), st -> step!(st, 1 / 2), PLAIN),
    (2, "_nominal", () -> init!(calendar()), st -> step!(st, 1 / 2), []),
    (3, "_retimed", () -> init!(calendar()), retime!, RETIMED),
    (
        4,
        "_sampled_nominal",
        () -> init!(calendar(; adaptive_nominal_quantum = 1 / 2, EQUAL...)),
        st -> step!(st, 1 / 2),
        SAMPLED,
    ),
    (5, "", () -> pair(; error_control = FIXED_RECOVERY), st -> step!(st, 1 / 2), []),
    (6, "_nominal", () -> init!(calendar(; error_control = RECOVERY)), st -> step!(st, 1 / 2), []),
    (7, "_retimed", () -> init!(calendar(; error_control = RECOVERY)), retime!, RETIMED),
    (
        8,
        "_sampled_nominal",
        () ->
            init!(calendar(; adaptive_nominal_quantum = 1 / 2, error_control = FIXED_RECOVERY)),
        st -> step!(st, 1 / 2),
        SAMPLED,
    ),
)

struct CountedNGPPlan{P}
    plan::P
    calls::Base.RefValue{Int}
end
function Base.:*(p::CountedNGPPlan, a::AbstractArray)
    p.calls[] += 1
    return p.plan * a
end

@testset "Planar NGP checkpoint budgets cover every native transform" begin
    calls = Ref(0)
    g = grid()
    f, b = CountedNGPPlan(g.plan, calls), CountedNGPPlan(g.iplan, calls)
    cells = FourierGrid{1,Float64,typeof(f),typeof(b)}(
        g.n,
        g.L,
        g.dx,
        g.midx,
        g.kfull,
        g.ik,
        g.kvec,
        f,
        b,
        ntuple(_ -> zeros(ComplexF64, g.n), 4)...,
    )
    # Each projection checks E and B with 7 + 6 transforms. One flight
    # has four projections and two derivative pairs at four calls each.
    cap = 4 * 13 + 2 * 4
    settings = (; control()..., max_fft_calls = cap, max_deposits = 5)
    ps = particles([0], [0]; q = 0, weight = 0)
    st = stepper([ps]; cells, error_control = settings)
    st.inner.Ex .= (1, -1, 1, -1)
    init!(st)
    in_directory() do dir
        raw, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
        for generation = 0:2
            if generation > 0
                calls[] = 0
                step!(st, 1 / 8)
                @test calls[] == cap
                @test st.state.current.costs.fft_calls == cap * generation
            end
            for operation in (
                () -> save_checkpoint(raw, st),
                () -> archive_run(archive, st; rng_seed = 1),
                () -> load_checkpoint!(st, raw),
                () -> load_archive!(st, archive),
            )
                calls[] = 0
                operation()
                @test calls[] == (iszero(generation) ? 13 : cap)
                @test st.inner.step[] == generation && !st.busy[]
            end
        end
        saved = H._checkpoint_state(st, st.species)
        # Rearranging a null field can conserve its energy while violating
        # the opening Gauss constraint. It must still fail before publication.
        damaged = deepcopy(saved)
        x = damaged.state.previous.fields.Ex
        x[1], x[2] = x[2], x[1]
        calls[] = 0
        @test_throws "field constraint differs" restore(st, damaged)
        @test calls[] <= cap && st.inner.step[] == 2 && !st.busy[]
        # Alter both charge copies together so equality alone cannot suffice.
        for boundary in (:previous, :current)
            damaged = deepcopy(saved)
            fields = damaged.state[boundary].fields
            fields.rho_n[1] = fields.rho_np1[1] = 1
            calls[] = 0
            @test_throws ArgumentError restore(st, damaged)
            @test calls[] <= cap && st.inner.step[] == 2 && !st.busy[]
        end
    end
end

@testset "Cumulative NGP work must admit a physical initial energy split" begin
    st = init!(calendar())
    step!(st, 1 / 8)
    step!(st, 1 / 8)
    saved = H._checkpoint_state(st, st.species)
    @test saved.state.current.initial_energy == 2
    # Preserve the total defect and the last macro increment. An opposite
    # shift in the two defects makes one of the initial energies negative.
    shift(x) = x + 4
    undo(x) = x - 4
    change_work(f, key) = put(f, :current, :work, key) ∘ put(f, :previous, :work, key)
    for change in (
        change_work(shift, :particle_defect) ∘ change_work(undo, :field_defect),
        change_work(undo, :particle_defect) ∘ change_work(shift, :field_defect),
        change_work(x -> x + Q(1 // 3), :work_raw_transverse),
    )
        damaged = merge(saved, (state = change(saved.state),))
        check_rejected(() -> restore(st, damaged), "measured energy or defect differs", st)
        original = st.state
        st.state = change(original)
        bad = st.state
        @test_throws "cumulative work differs from its final energy" step!(st, 1 / 8)
        @test st.state === bad && st.inner.step[] == 2 && !st.busy[]
        st.state = original
    end
    @test restore(st, saved) === st
end

@testset "Each checkpoint schema continues its run and refuses damaged files" begin
    @testset "schema $number" for (number, policy, fresh, advance!, refused) in SCHEMAS
        st = fresh()
        advance!(st)
        state = H._checkpoint_state(st, st.species)
        name = Symbol(:full_time_one_sided_ngp, policy)
        @test (state.schema_version, state.phase_policy) == (number, name)
        check_restart(fresh, advance!; refused)
    end

    st = pair()
    other = pair(; error_control = RECOVERY)
    @test_throws "schema, grid or configuration differs" restore(
        st,
        H._checkpoint_state(other, other.species),
    )
    in_directory() do directory
        # A file also brings back what a run does not change.
        path, saved = joinpath(directory, "seed"), saved_state(st)
        save_checkpoint(path, st)
        ps = first(st.species)
        ps.weight .+= 1
        ps.id .+= 1
        ps.tag .+= 1
        ps.q, ps.m = 2, 3
        load_checkpoint!(st, path)
        @test isempty(differences(saved_state(st), saved))
        seed = deserialize(path)
        for (message, change) in (
            "initialized seed phase differs" => now(1 / 4, :clock, :next_h),
            "unexpected macro history" => put((;), :state, :report),
        )
            serialize(path, change(seed))
            check_rejected(() -> load_checkpoint!(st, path), message, st)
        end
    end
    # No file shows that two arrays share their memory, or that the model uses one of them.
    state = deepcopy(H._checkpoint_state(st, st.species))
    for (message, shared) in (
        "storage roles overlap" => reshape(state.state.current.fields.Ey, 4),
        "must not retain live solver objects" => st.inner.Ey,
    )
        check_rejected(() -> restore(st, now(shared, :fields, :Bz)(state)), message, st)
    end
    # Particles at rest without a field have no energy at all.
    rest = init!(stepper([particles([0], [0]; q) for q in (1, -1)]))
    @test restore(rest, H._checkpoint_state(rest, rest.species)) === rest
end

@testset "Replay cannot hide missing work from earlier smooth flights" begin
    st = init!(calendar())
    step!(st, 1 / 8)
    step!(st, 1 / 8)
    saved = H._checkpoint_state(st, st.species)
    prior = saved.state.previous.costs
    # A common offset cancels from the replayed increment but conflicts
    # with the cumulative particle and coupling work.
    shift = now(raise, :work, :work_used) ∘ put(raise, :state, :previous, :work, :work_used)
    check_rejected(() -> restore(st, shift(saved)), "measured energy or defect differs", st)
    for name in (:force_evals, :deposits, :fft_calls, :report_cells)
        remove(x) = x - getproperty(prior, name)
        change = now(remove, :costs, name) ∘ put(remove, :state, :previous, :costs, name)
        check_rejected(() -> restore(st, change(saved)), "prior work counters differ", st)
    end
end

@testset "The preceding NGP flight constrains its clocks and stage counts" begin
    for settings in (control(), RECOVERY)
        st = init!(stepper([particles([0], [0]; weight = 0)]; error_control = settings))
        step!(st, 1 / 8)
        step!(st, 1 / 8)
        saved = H._checkpoint_state(st, st.species)
        prior = saved.state.previous
        @test (prior.costs.trials, prior.costs.fft_calls) == (1, 60)
        @test (prior.clock.last_sub_dt, prior.clock.next_h) == (1 / 8, 1 / 4)
        # Each altered hint still allows the entire second request.
        before(h, name) = put(h, :state, :previous, :clock, name)
        short = before(1 / 16, :last_sub_dt) ∘ before(1 / 8, :next_h)
        check_rejected(() -> restore(st, short(saved)), "clocks differ", st)
        hint = before(3 / 16, :next_h)
        check_rejected(() -> restore(st, hint(saved)), "prior recommendation differs", st)
        fft = now(lower, :costs, :fft_calls) ∘ put(lower, :state, :previous, :costs, :fft_calls)
        check_rejected(() -> restore(st, fft(saved)), "prior work counters differ", st)
        @test restore(st, saved) === st
    end
    st = init!(stepper([particles([0, 1], [0, 0]; weight = 0)]))
    step!(st, 1)
    step!(st, 1 / 8)
    saved = H._checkpoint_state(st, st.species)
    prior = saved.state.previous.costs
    @test (prior.trials, prior.force_evals, prior.deposits) == (2, 8, 20)
    for name in (:force_evals, :deposits)
        change = now(lower, :costs, name) ∘ put(lower, :state, :previous, :costs, name)
        check_rejected(() -> restore(st, change(saved)), "prior work counters differ", st)
    end
    @test restore(st, saved) === st
end

@testset "A new macro cannot adopt a damaged boundary" begin
    # Both beams are neutral together, even with the wrong owner at a tie.
    st = init!(calendar())
    for row in st.state.current.owners
        row[1] = 1
    end
    @test_throws "initialized seed phase differs" step!(st, 1 / 8)
    @test iszero(st.inner.step[]) && !st.busy[]
    # A one-ulp loss in elapsed time can fit the clock bounds, but the
    # final flight still records exactly one unit of elapsed time.
    st = step!(init!(stepper(streams())), 1)
    damaged = put(Q(prevfloat(1.0)), :current, :clock, :elapsed)(st.state)
    st.state = damaged
    @test_throws "carried history differs" step!(st, 1 / 8)
    @test st.state === damaged && !st.busy[]
    for seed in (true, false)
        st = init!(calendar())
        seed || step!(st, 1 / 8)
        original = st.state
        for change in (
            put(x -> x / 2, :current, :clock, :next_h),
            put(raise, :current, :work, :field_defect),
            put(raise, :current, :costs, :report_cells),
            put(raise, :current, :localization, :root_candidates),
        )
            damaged = change(original)
            st.state = damaged
            message = seed ? "initialized seed phase differs" : "carried history differs"
            @test_throws message step!(st, 1 / 8)
            @test st.state === damaged && !st.busy[]
        end
    end
end

@testset "A carried owner fixes the force at a stationary tie" for T in (Float32, Float64)
    # The alternating Ey has zero spectral derivative. A zero-weight
    # tracer remains on its cut with unit charge-to-mass ratio. The two
    # neighbors give opposite accelerations with identical charge arrays.
    for (cut, owner, other, sign) in ((1 / 2, 2, 1, -1), (7 / 2, 1, 4, 1))
        ps = particles([cut], [0]; weight = 0, T)
        st = stepper([ps]; cells = grid(4, T))
        st.inner.Ey .= (1, -1, 1, -1)
        h = T(1 / 8)
        step!(init!(st), h)
        @test st.state.current.owners == [[owner]]
        @test ps.v[2] == [sign * h]
        st.state.current.owners[1][1] = other
        damaged = st.state
        for action in (s -> step!(s, h), s -> step!(s, zero(T)), electromagnetic_diagnostics)
            @test_throws "carried owners differ" action(st)
            @test st.state === damaged && !st.busy[]
            @test st.inner.step[] == 1 && ps.v[2] == [sign * h]
        end
        st.state.current.owners[1][1] = owner
        step!(st, h)
        @test ps.v[2] == [2 * sign * h]
    end
end

@testset "A carried owner follows a leftward crossing at the seam" begin
    ps = particles([0], [-1]; weight = 0)
    st = step!(init!(stepper([ps])), 1 / 2)
    @test electromagnetic_diagnostics(st).owners == [[4]]
    @test ps.x[1] == [7 / 2]
    st.state.current.owners[1][1] = 1
    @test_throws "carried owners differ" step!(st, 1 / 8)
    @test st.inner.step[] == 1 && !st.busy[]
    st.state.current.owners[1][1] = 4
    step!(st, 1 / 8)
    @test ps.x[1] == [27 / 8]
end

@testset "Retiming cannot shift an already pending deadline" begin
    st = step!(init!(calendar()), 1 / 8)
    set_empic1d_schedule!(st; species_dt = [1 / 4, 1 / 4])
    held = st.state.current.calendar
    @test (held.last[1], held.next[1]) == (0, 1 // 2)
    # Keep the interval length, lattice and ordering around source time.
    held.last[1] += 1 // 16
    held.next[1] += 1 // 16
    @test_throws "carried calendar differs" step!(st, 1 / 2)
    @test st.inner.step[] == 1 && !st.busy[]
    held.last[1] -= 1 // 16
    held.next[1] -= 1 // 16
    step!(st, 1 / 2)
    @test electromagnetic_diagnostics(st).last_deadline[1] == 1 // 2
end

@testset "A crossing can leave elapsed time below the requested duration" begin
    # The gap after the first crossing falls strictly between two Float64s.
    beams = [particles([0.2], [3 / 4]; q) for q in (1, -1)]
    settings = (; RECOVERY..., h_max = 1.0)
    st = init!(stepper(beams; error_control = settings))
    step!(st, 1)
    step!(st, 1 / 8)
    saved = H._checkpoint_state(st, st.species)
    previous = saved.state.previous
    @test previous.clock.elapsed < previous.clock.source_time == 1
    @test length(saved.state.report.accepted) == 1
    @test restore(st, saved) === st

    # Changing both boundaries and the replayed elapsed receipt keeps the
    # latest step self-consistent. The earlier history is impossible.
    earlier(change, path...) = put(change, :state, :previous, path...)
    later(t) = t - Q(nextfloat(0.0)) / 3
    receipt = put(later, :state, :report, :accepted, 1, :elapsed_after)
    shifted = earlier(later, :clock, :elapsed) ∘ now(later, :clock, :elapsed) ∘ receipt
    count = saved.state.current.costs.trials + 1
    extra = now(count + 1, :clock, :step) ∘ earlier(count, :clock, :step)
    message = "clocks differ from represented interval history"
    for change in (shifted, extra, earlier(2.0, :clock, :last_dt))
        check_rejected(() -> restore(st, change(saved)), message, st)
    end
    st.state = put(later, :current, :clock, :elapsed)(st.state)
    @test_throws message step!(st, 0)
    @test restore(st, saved) === st
end

@testset "Retiming keeps an existing pending deadline" for settings in (control(), RECOVERY)
    st = init!(calendar(; error_control = settings))
    step!(st, 1 / 8)
    set_empic1d_schedule!(st; species_dt = [1 / 4, 1 / 4])
    step!(st, 1 / 8)
    saved = H._checkpoint_state(st, st.species)
    @test saved.state.current.calendar.next[1] == 1 // 2
    @test restore(st, saved) === st
    shift(boundary, name) = put(t -> t + 1 // 48, :state, boundary, :calendar, name, 1)
    row(boundary) = shift(boundary, :last) ∘ shift(boundary, :next)
    change = row(:previous) ∘ row(:current)
    message = "persistent NGP deadlines differ from represented intervals"
    check_rejected(() -> restore(st, change(saved)), message, st)
end

@testset "Altered models and invalid input are rejected" begin
    # Edit a new model, then advance it.
    function after(edit!; act! = st -> step!(st, 1 / 2), model = pair)
        return function ()
            st = model()
            edit!(st)
            return act!(st)
        end
    end
    act(act!) = after(st -> nothing; act!)
    # Change the private record of the model after its first step.
    record(change; act! = charge_conservation_residual, model = pair) =
        after(st -> (step!(st, 1 / 2); st.state = change(st.state)); act!, model)
    build(species = charged_pair(); options...) =
        () -> stepper(species; mobile = [true, false], options...)
    nominal, vectors = (; species_dt = [1 / 2, 0], event_budget = 8), charged_pair()
    views = map(vectors) do ps
        x = map(array -> view(array, :), ps.x)
        return ParticleSet{1,Float64}(x, ps.v, ps.weight, ps.id, ps.tag, ps.q, ps.m)
    end
    tiny = big"1e-400"
    check_inputs(
        "initialize the persistent NGP collection" => () -> step!(build()(), 1 / 2),
        "population count is fixed" => act(st -> step!(st, st.species[1:1], 1)),
        "population or backing identity changed" => act(st -> step_empic!(st, charged_pair(), 1)),
        "population or backing identity changed" =>
            act(st -> restore(st, H._checkpoint_state(st, st.species), charged_pair())),
        "population or backing identity changed" =>
            after(st -> st.species[1].weight = copy(st.species[1].weight)),
        "particle array v2 must use one-based axes" => act() do st
            state = H._checkpoint_state(st, st.species)
            resize!(st.species[1].v[2], 1)
            return restore(st, state)
        end,
        "species vector must use one-based axes" => act(st -> step!(st, shifted(st.species), 1)),
        "species vector must use one-based axes" => build(shifted(charged_pair())),
        "charges and masses are fixed" => after(st -> st.species[1].m = 2),
        # The first ID, 1, also says that only the first population moves.
        "mobility and particle storage must be independent" =>
            after(st -> st.inner.collection.mobile.chunks = st.species[1].id),
        "collection or Fourier configuration changed" => after(st -> st.inner.c = 3),
        "field and clock identities are fixed" => after(st -> st.inner.Ey = zeros(4)),
        "field and clock identities are fixed" => after(st -> st.inner.time = Ref(0.0)),
        "published state changed" => after(st -> st.inner.Ey[1] = 1),
        "published state changed" =>
            after(st -> st.inner.Ey[1] = 1; act! = st -> H._checkpoint_state(st, st.species)),
        "published state changed" => after(st -> reverse!(st.inner.collection.owners)),
        "published state changed" => after(st -> pop!(st.state.current.species)),
        "seed fields must be finite" => after(st -> st.inner.Ey[1] = NaN; act! = init!),
        "duration must remain represented" => act(st -> step!(st, tiny)),
        "before conversion" => act(st -> step!(st, prevfloat(BigFloat(2floatmin())))),
        "requires the last macro duration" => act(st -> charge_conservation_residual(st, 1 / 4)),
        "requires the last macro duration" => act(st -> charge_conservation_residual(st, tiny)),
        "construct persistent NGP with species_dt" =>
            act(st -> set_empic1d_schedule!(st; event_budget = 4)),
        "requires represented pending intervals and sample" => after(
            st -> st.state = put(1.0, :current, :clock, :next_h)(st.state);
            model = SCHEMAS[4][3],
        ),
        "below the minimum shared interval" =>
            () -> set_empic1d_schedule!(init!(calendar()); species_dt = [1 / 256, 1 / 256]),
        "phase differs from its pending interval" =>
            record(put(raise, :current, :calendar, :next, 1); model = SCHEMAS[2][3]),
        "needs the preceding macro boundary" => record(put(nothing, :previous)),
        "lacks the last macro report" => record(put(nothing, :report)),
        "cumulative work differs from its final energy" =>
            record(put(Q(9), :current, :initial_energy); act! = st -> step!(st, 1 / 2)),
        "ordinary Vector particle storage" => build(views),
        "exact power-of-two periodic spacing" => build(; cells = grid(; cell = 3 / 4)),
        "exact power-of-two periodic spacing" => build(; cells = grid(1)),
        "unsupported coupled pair/metric/domain" =>
            build(; error_control = merge(control(), (; domain = :cic_tsc_continuous_v1))),
        "localization budgets must be positive" => build(; max_crossings = 0),
        "localization evaluation budget exhausted" =>
            () -> step!(pair(; max_evaluations = 1), 1 / 2),
        "deposits work budget exhausted: required=3" =>
            () -> pair(; error_control = merge(control(), (; max_deposits = 1))),
        "charge atol must remain represented" => build(; charge_atol = tiny),
        "impulse rtol must be below one" => build(; jump_rtol = 1),
        "event_budget requires nominal species_dt" => build(; event_budget = 8),
        "below the minimum shared interval" => build(; species_dt = [1 / 256, 0], event_budget = 8),
        "requires species_dt and event_budget" => build(; adaptive_nominal_quantum = 1 / 8),
        "quantum must be real" => build(; nominal..., adaptive_nominal_quantum = "1/8"),
        "exact power of two within h_min" => build(; nominal..., adaptive_nominal_quantum = 3 / 16),
    )

    g, still, mobile = grid(), zeros(4), [true, false]
    fields = (Ex = still, Ey = still, Bz = still)
    function advance(
        dt = 1 / 2;
        species = vectors,
        owners = nothing,
        seed = fields,
        proposal = control(),
        options...,
    )
        return () -> empic1d_ngp_macro(g, species, owners, seed, dt, proposal; mobile, options...)
    end
    # Even an empty step checks the particles.
    hold(edit!) = (list = charged_pair(); edit!(first(list)); advance(0; species = list))
    long = control(; h_max = 1)
    trial(species, horizon; seed = fields, options...) =
        () -> empic1d_ngp_trial(g, species, nothing, seed, horizon, long; options...)
    rows(last, next) = (last = Q[last, 0], next = Q[next, 0])
    interval, start = (interval = (1 / 2, 0.0), budget = 8), Q(1 // 4)
    planned(; options...) = advance(; nominal = interval, options...)
    # Detached macros accept caller-supplied rational origins and calendars.
    origin = Q(1 // 3)
    detached = advance(
        1 / 8;
        source_time = origin,
        elapsed = origin,
        nominal = interval,
        calendar = rows(origin - 1 // 8, origin + 3 // 8),
        pending = interval.interval,
    )()
    @test detached.phase.source_time == detached.phase.elapsed == origin + 1 // 8
    @test detached.phase.calendar.last[1] == origin - 1 // 8
    # In half a unit of time the field 2^1020 changes the velocity of this particle by 2^1024.
    light = [particles([0], [0]; q = 32, weight = 0)]
    fast = [particles([0], [0]; w = [floatmax()], weight = 4), particles([0], [0]; q = -4)]
    # Without its alternating part, this current grows by one half in the second cell.
    streaks = 0.9 * floatmax() .* [1, 1, 1, -1]
    crowd = [particles(0:3, still; w = streaks), particles(0:3, still; q = -1)]
    check_inputs(
        "not uniquely lifted for population 1" => trial([particles([1 / 2], [1])], 1),
        "horizon exceeds its represented bounds" => trial(streams(), 2),
        "before conversion" => trial(streams(), prevfloat(BigFloat(2floatmin()))),
        "nonfinite_velocity at" =>
            trial(light, 1 / 2; seed = merge(fields, (; Ey = fill(2.0^1020, 4)))),
        "nonfinite_current at ngp_raw" => trial(fast, 1 / 2),
        "nonfinite_current at ngp_raw" => advance(; species = fast),
        "nonfinite_current at low" => trial(crowd, 1 / 2),
        "planar velocities and fixed rows" => hold(ps -> ps.v[3] .= 1),
        "particle mass m must be finite and positive" => hold(ps -> ps.m = -1),
        "species vector must use one-based axes" => advance(; species = shifted(vectors)),
        "macro duration must remain represented" => advance(tiny),
        "before conversion" => advance(prevfloat(BigFloat(2floatmin()))),
        "time must remain represented" => advance(; time = tiny),
        "clocks must be finite and nonnegative" => advance(; source_time = Q(-1)),
        "next interval is outside its proposal" => advance(; next_h = 1),
        "before conversion" => advance(
            0;
            proposal = control(; h_min = 2floatmin()),
            next_h = prevfloat(BigFloat(2floatmin())),
        ),
        "must match the finite planar grid" => advance(; charge_before = zeros(3)),
        "changed the carried owner charge" => advance(; charge_before = ones(4)),
        "macro mobility rows differ" => advance(; mobile = [true]),
        "macro owner rows differ" => advance(; owners = [[1], [1]]),
        "attempt budget exhausted" => advance(1; proposal = control(; trials = 1)),
        "below its represented h_min" => advance(1 / 256),
        "finite planar grid vectors" => advance(; seed = merge(fields, (; Ey = fill(NaN, 4)))),
        "field_constraint at origin" => advance(; seed = merge(fields, (; Ex = [9.0, 0, 0, 0]))),
        "requires a represented species proposal" => advance(; pending = (0.0, 0.0)),
        "requires a closed nominal proposal" => advance(; nominal = (; budget = 8)),
        "proposal is not represented" => advance(; nominal = (interval = (1 // 2, 0), budget = 8)),
        "below the minimum shared interval" =>
            advance(; nominal = (interval = (1 / 256, 0.0), budget = 8)),
        "nominal calendar rows differ" => planned(; source_time = start),
        "pending interval rows differ" => planned(; pending = (0.0,)),
        "require zero calendar entries" => planned(; calendar = rows(0, 1)),
        "nominal deadlines must be finite" =>
            planned(; source_time = start, calendar = rows(1 // big(0), 1)),
        "differs from the represented bounds" =>
            planned(; source_time = start, calendar = rows(0, 1 // 2), pending = (0.0, 0.0)),
    )
    exhausted = ArgumentError("planar NGP localization evaluation budget exhausted")
    @test_throws exhausted trial(streams(), 1 / 4; max_evaluations = 1)()
    st = pair()
    without_subnormals() do
        message = "coupled control requires nearest rounding"
        check_inputs(message => build(), message => () -> init!(st), message => advance(0))
    end
end
