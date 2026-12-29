# Locks, checkpoints and invalid input of the model for particles that lose momentum by
# radiation.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/radiating_empic.jl")
include("support/saved_states.jl")
include("support/watched_species.jl")

schedule!(st, _) = set_empic_schedule!(st; species_stride = [1, 0])
ledger(st, _) = radiation_ledger(st)
observed(st, _) = radiation_ledger(identity, st)

@testset "An operation locks the model, and a locked model refuses all of them" begin
    st, species = beam((; species_stride = [1, 0]))
    list = Watched(species, st, Bool[])
    step!(st, list)
    @test !isempty(list.locked) && all(list.locked) && !st.busy[]
    @test !radiation_ledger(_ -> st.busy[], st)
    st.busy[] = true
    for operate in (
        init!,
        step!,
        schedule!,
        ledger,
        observed,
        electromagnetic_diagnostics,
        (st, sets) -> save_checkpoint("unused", st, sets),
        (st, sets) -> load_checkpoint!(st, sets, "unused"),
        (st, sets) -> archive_run("unused", st, sets; rng_seed = 1),
        (st, sets) -> load_archive!(st, sets, "unused"),
    )
        @test_throws "concurrent or reentrant" operate(st, species)
    end
end

# docs/RADIATING_EMPIC.md lists the source policy and the number of each checkpoint schema,
# here for a fixed and for a variable step. A receiver adds six to the number.
const FULL = :full_time_projected_euler_heun_radiation
const DIVIDED, CALENDAR = :post_due_lorentz_pre_drift, :post_persistent_kick_pre_drift
const SCHEMAS = [
    ((;), :post_lorentz_pre_drift => 1, Symbol(:variable_, DIVIDED) => 4),
    ((; n_sub = 2), DIVIDED => 2, Symbol(:variable_, DIVIDED) => 4),
    ((; species_stride = [1, 0]), DIVIDED => 2, Symbol(:variable_, DIVIDED) => 4),
    (SCHEDULES.calendar, CALENDAR => 3, Symbol(:variable_, CALENDAR) => 5),
    (FULL_TIME, FULL => 6, FULL => 6),
]

@testset "Each checkpoint schema continues its run" begin
    # A model has a variable step and a receiver, or neither of them.
    for (options, fixed, variable) in SCHEMAS, both in (false, true)
        receiver = both ? (; capacity = 1) : nothing
        runs = [beam(options; variable_dt = both, receiver) for _ = 1:2]
        step!(first(runs)...)
        state = H._checkpoint_state(first(runs)...)
        policy, number = both ? variable : fixed
        @test (state.source_policy, state.schema_version) == (policy, number + 6both)
        # A restart replaces the particles, whatever they hold.
        fill!(last(last(runs))[1].v[1], NaN)
        H._restore_checkpoint_state!(last(runs)..., deepcopy(state))
        a, b = map(runs) do run
            step!(run...)
            return contents(H._checkpoint_state(run...))
        end
        @test isempty(differences(a, b))
    end
end

populations(change) = put(sets -> map(change, sets), :inner, :species)

# Take steps of the given lengths.
function advance(run, intervals...)
    foreach(h -> step!(run..., h), intervals)
    return run
end

@testset "Damaged and foreign checkpoints are rejected" begin
    late = (1.0, 2)
    check_restart(
        received,
        (run...) -> advance(run, 1 / 16, 1 / 16);
        refused = [
            "missing required fields" => state -> Base.structdiff(state, (; ledger = 0)),
            "checkpoint schema or source phase" => put(1, :schema_version),
            "source configuration differs" => put(1 / 8, :dt),
            "electromagnetic collection checkpoint schema" => put(:empic, :inner, :integrator),
            "requires its matching relativistic model" => put(2.0, :inner, :c),
            "source and field clocks differ" => put(late, :source_clock),
            "fixed macro timestep history" => put(1 / 8, :inner, :last_dt),
            "fixed field timestep history" => put(1 / 32, :inner, :last_sub_dt),
            "differs from the fixed field interval count" =>
                put(late, :source_clock) ∘ put(first(late), :inner, :time),
            "invalid radiating EMPIC ledger" => put(nothing, :ledger),
            "invalid radiating EMPIC transfer" => put(Q(-1), :ledger, :last, :energy),
            "cumulative transfer differs" => put(Q(1), :ledger, :last, :energy),
            "receiver configuration differs" => put(Q(1), :receiver, :capacity),
            "needs exact opening and closing" => put(nothing, :receiver_history),
            "opening inventory is inconsistent" => put(Q(1), :receiver_history, :before, :released),
            "momentum differs from the incident share" =>
                put((Q(1), Q(0), Q(0)), :receiver_history, :before, :absorbed, :momentum),
            "cooling and absorption do not replay" =>
                put(Q(1), :receiver_history, :after, :released),
            "requires matching counts and q/m" => populations(p -> merge(p, (; m = 2.0))),
            "requires ordinary particle vectors" =>
                populations(p -> merge(p, (; weight = view(p.weight, :)))),
            "requires ordinary field arrays" => put(rho -> view(rho, :), :inner, :fields, :rho_n),
        ],
    )
    # The state holds no kick of the electrons since the last boundary.
    check_restart(
        () -> advance(beam(SCHEDULES.calendar), 1 / 4),
        (run...) -> advance(run, 1 / 8);
        refused = [
            "cannot match its accepted macro phase" => put(1.0, :source_phase, :public_before),
            "cannot match its accepted macro phase" => put(0.0, :source_phase, :public_before),
            "differs from its exact event calendar" => put(Q(1), :source_phase, :exact_after),
            "drag work without an active due kick" =>
                state -> put(state.ledger.total, :ledger, :last)(state),
        ],
    )
    check_restart(
        () -> beam(FULL_TIME),
        (run...) -> advance(run, 1 / 8);
        refused = [
            "duration policy differs" => put(false, :variable_dt),
            "configuration or ledger differs" => put(Q(1), :ledger, :total, :energy),
            "full-time source clock differs" => put(Q(1), :source_phase, :exact_after),
        ],
    )

    function refuse(message, model, saved, change)
        state = change(H._checkpoint_state(saved...))
        check_rejected(() -> H._restore_checkpoint_state!(model..., state), message, model...)
    end
    refuse(
        "differs from its actual field intervals",
        beam(),
        advance(beam(), 1 / 4),
        put(Q(1), :source_phase, :exact_after),
    )
    refuse(
        "inactive radiating EMPIC ledger must be zero",
        beam(; drag = 0),
        advance(beam(; drag = 0), 1 / 4),
        put(Q(1), :ledger, :total, :energy),
    )
    # The steps of a run with a variable step do not fit a model with a fixed one.
    clockless(state) = Base.structdiff(state, (; source_phase = 0))
    refuse(
        "exact event time differs from its macro count",
        beam(SCHEDULES.calendar; variable_dt = false),
        advance(beam(SCHEDULES.calendar), 1 / 8, 1 / 4),
        clockless ∘ put(3, :schema_version) ∘ put(CALENDAR, :source_policy),
    )
    refuse(
        "full-time clock differs from its fixed macro phase",
        beam(FULL_TIME; variable_dt = false),
        advance(beam(FULL_TIME), 1 / 8),
        put(false, :variable_dt) ∘ put(nothing, :source_phase),
    )
    # A receiver has nothing to release before the second step, even if the first one fills it.
    capacity, released = Q(2)^-20, Q(2)^-30
    absorbed = put(capacity + released, :receiver_history, :before, :absorbed, :energy)
    refuse(
        "energy differs from the integrated loss",
        received(; capacity),
        advance(received(; capacity), 1 / 16, 1 / 16),
        absorbed ∘ put(released, :receiver_history, :before, :released),
    )
end

@testset "The exact radiation clock agrees with earlier rounded field steps" begin
    # Keep both the latest exact duration and the complete public clock intact.
    shift = put(raise, :source_phase, :exact_before) ∘ put(raise, :source_phase, :exact_after)
    for durations in ((0.1, 0.2), (0.1, 0.2, 0.1))
        check_restart(
            () -> beam((; n_sub = 3)),
            (run...) -> advance(run, durations...);
            refused = ["prior clock differs from its history" => shift],
        )
    end
    # An exact half-ulp tie must round to the even neighbour. Three
    # repetitions of the fast interval below reproduce the public clock,
    # but no represented macro interval divided by three can yield it.
    h = 1 / 8
    fast = nextfloat(h / 3)
    @test h / 3 < fast < nextfloat(h) / 3
    @test fast + fast + fast == h
    for (n_sub, durations, offset) in
        ((1, (nextfloat(h), h / 2, h), -Q(eps(3 / 16)) / 2), (3, (h, h / 2), 3Q(eps(h / 3))))
        move = x -> x + offset
        damage = put(move, :source_phase, :exact_before) ∘ put(move, :source_phase, :exact_after)
        check_restart(
            () -> beam((; n_sub); receiver = (; capacity = 1)),
            (run...) -> advance(run, durations...);
            refused = ["prior clock differs from its history" => damage],
        )
    end
end

@testset "A fixed field clock must replay before observation, advance or save" begin
    receiver = (capacity = 1 // 16, cooling_power = 1 // 32)
    for options in ((;), (; n_sub = 3, species_stride = [3, 0]))
        st, sets = beam(options; variable_dt = false, receiver)
        for _ = 1:2
            step!(st, sets)
        end
        saved = saved_state(st, sets)
        clock = st.source_clock
        @test clock[1] == foldl(+, fill(st.fast_dt, clock[2] * st.n_sub))
        # Corrupt both clocks together. Equality alone cannot detect this.
        st.inner.time[] = nextfloat(clock[1])
        st.source_clock = (st.inner.time[], clock[2])
        damaged = st.source_clock
        for call in (ledger, observed, electromagnetic_diagnostics, H._checkpoint_state, step!)
            @test_throws "differs from the fixed field interval count" call(st, sets)
            @test st.source_clock == (st.inner.time[], st.inner.step[]) == damaged
            @test !st.busy[]
        end
        st.inner.time[] = clock[1]
        st.source_clock = clock
        @test isempty(differences(saved, saved_state(st, sets)))
        without_subnormals() do
            @test_throws "nearest rounding and gradual underflow" radiation_ledger(st)
        end
    end
end

@testset "A stride change preserves the previous kick interval" begin
    # Near the integer limit many adjacent kick counts have the same
    # Float32 duration. Only the even field count admits stride two.
    odd = typemax(Int)
    half = 1.0f0 / (odd ÷ 2)
    @test H._empic_has_dividing_stride(odd - 1, 1.0f0, half)
    @test !H._empic_has_dividing_stride(odd, 1.0f0, half)

    function advance_and_reschedule(st, sets)
        step!(st, sets)
        set_empic_schedule!(st; species_stride = [1, 0])
    end
    message = "prior kick interval has no admissible stride"
    # Both forgeries lie between the field and macro intervals. Neither
    # two kicks in three fields nor four in six can be equally spaced.
    cases = ((3, 3, 1 / 8, false), (6, 2, 1 / 16, true))
    for (n_sub, stride, forged, variable_dt) in cases
        options = (; n_sub, species_stride = [stride, 0])
        make = () -> beam(options; variable_dt, receiver = (capacity = 1,))
        check_restart(
            make,
            advance_and_reschedule;
            refused = [message => put(forged, :inner, :last_species_dt, 1)],
        )
        st, sets = make()
        advance_and_reschedule(st, sets)
        saved = saved_state(st, sets)
        history = H._empic_collection(st.inner).schedule.last_species_dt
        expected = st.dt / (n_sub ÷ stride)
        @test history[1] == expected
        history[1] = forged
        for call in (ledger, schedule!, electromagnetic_diagnostics, H._checkpoint_state, step!)
            @test_throws message call(st, sets)
            @test history[1] == forged && !st.busy[]
        end
        history[1] = expected
        @test isempty(differences(saved, saved_state(st, sets)))
    end
end

@testset "Changing both receiver totals cannot hide impossible transfers" begin
    # A saturated first step still fixes the mount's momentum. Shift both
    # endpoints equally so the most recent transfer replays unchanged.
    capacity = Q(2)^-20
    kick(p) = (p[1] + 1, p[2], p[3])
    impulse =
        put(kick, :receiver_history, :before, :absorbed, :momentum) ∘
        put(kick, :receiver_history, :after, :absorbed, :momentum)
    check_restart(
        () -> received(; capacity),
        (run...) -> advance(run, 1 / 16, 1 / 16);
        refused = ["momentum differs from the incident share" => impulse],
    )

    # Start with no force. Only the field built by the first current can
    # produce a drag loss, so the first deposit comes one interval later.
    function delayed()
        st, sets = beam(; receiver = (; capacity, cooling_power = 1))
        foreach(a -> fill!(a, 0), (st.inner.E..., st.inner.B...))
        init!(st, sets)
        step!(st, sets)
        @test iszero(radiation_ledger(st).total.energy)
        step!(st, sets)
        total = radiation_ledger(st).receiver.total
        @test total.absorbed.energy == capacity && iszero(total.released)
        @test total.escaped.energy > 0
        return st, sets
    end
    check_restart(
        delayed,
        (run...) -> advance(run, 1 / 8);
        refused = ["momentum differs from the incident share" => impulse],
    )

    # Cooling can empty a full receiver in a single fixed interval.
    # Claim it only released half a tank and held the other half at the
    # start of step three. Adjust both closing totals to replay that step.
    function partial(state)
        for endpoint in (:before, :after)
            path = (:receiver_history, endpoint)
            state = put(q -> q - capacity, path..., :absorbed, :energy)(state)
            loss = endpoint === :before ? capacity / 2 : capacity
            state = put(q -> q - loss, path..., :released)(state)
        end
        return state
    end
    check_restart(
        () -> received(; capacity),
        (run...) -> advance(run, 1 / 16, 1 / 16, 1 / 16);
        refused = ["cooled too little after saturation" => partial],
    )

    # Add fictitious cooling and equal absorption. Storage, the latest
    # exchange and the energy balance are unchanged at both endpoints.
    function excess(amount)
        add(q) = q + amount
        return function (state)
            for endpoint in (:before, :after)
                state = put(add, :receiver_history, endpoint, :released)(state)
                state = put(add, :receiver_history, endpoint, :absorbed, :energy)(state)
            end
            return state
        end
    end
    message = "exceeds prior cooling budget"
    check_restart(
        () -> received(; capacity),
        (run...) -> advance(run, 1 / 16, 1 / 16, 1 / 16);
        refused = [message => excess(capacity)],
    )
    # For a variable clock, the opening exposure bounds all prior cooling.
    receiver = (; capacity, cooling_power = capacity / 4)
    check_restart(
        () -> beam(; receiver),
        (run...) -> advance(run, 1 / 4, 1 / 8, 1 / 16);
        refused = [message => excess(capacity / 4)],
    )
end

@testset "An empty species has no radiation work" begin
    function empty_beam(options = (;), rows = 0)
        species = [ParticleSet{1,Float64}(rows; q = -1, m = 1), particles((0, 0, 0); q = 1)]
        fill!(first(species).weight, 0)
        inner = EMPIC(
            grid(),
            species;
            c = C,
            relativistic = true,
            mobile = [true, false],
            background_charge = -DENSITY,
            options...,
        )
        st = RadiatingEMPICStepper(inner, species; dt = 1 / 4, radiation_coefficients = (DRAG, 0))
        return init!(st, species), species
    end
    fictitious = put(Q(1), :ledger, :total, :energy) ∘ put(Q(1), :ledger, :last, :energy)
    check_restart(
        empty_beam,
        step!;
        refused = ["inactive radiating EMPIC ledger must be zero" => fictitious],
    )

    # A matching edit to the particle defect closes the energy identities
    # without supplying a radiating particle in either interval.
    coupled() = empty_beam(FULL_TIME)
    twice(st, sets) = (step!(st, sets); step!(st, sets))
    function invented_loss(state)
        phase = (:inner, :coupled_phase)
        for tail in ((:radiation_before, :energy), (:defects_before, :particle))
            state = put(Q(1), phase..., :report, tail...)(state)
        end
        for tail in ((:radiation, :total, :energy), (:particle_defect,))
            state = put(Q(1), phase..., tail...)(state)
        end
        return put(Q(1), :ledger, :total, :energy)(state)
    end
    st, sets = coupled()
    twice(st, sets)
    saved = H._checkpoint_state(st, sets)
    damaged = invented_loss(saved)
    refusal = "inactive radiating EMPIC ledger must be zero"
    @test_throws refusal H._validate_checkpoint_state(damaged.inner, st.inner)
    check_restart(() -> empty_beam(SCHEDULES.calendar, 1), step!; refused = [refusal => fictitious])
    check_restart(coupled, twice; refused = [refusal => invented_loss])
    check_restart(() -> empty_beam(FULL_TIME, 1), twice; refused = [refusal => invented_loss])
end

@testset "A zero-weight kick cannot deliver radiation or reset the cooling clock" begin
    capacity = Q(2)^-20
    function source(active, variable_dt, receiver)
        sets = [
            particles((reim(START)..., 0); q = -1),
            particles((reim(START)..., 0); q = -1),
            particles((0, 0, 0); q = 1),
        ]
        fill!(sets[3-active].weight, 0)
        inner = EMPIC(
            grid(),
            sets;
            c = C,
            mobile = [true, true, false],
            relativistic = true,
            species_dt = [1.0, 1 / 4, 0],
            event_budget = 16,
        )
        foreach(fill!, (inner.E[1], inner.E[2], inner.B[3]), (reim(SEED)..., B))
        st = RadiatingEMPICStepper(
            inner,
            sets;
            dt = 1 / 4,
            radiation_coefficients = (DRAG, DRAG, 0),
            radiation_receiver = receiver,
            variable_dt,
        )
        return init!(st, sets), sets
    end
    for variable_dt in (false, true), cooled in (false, true)
        receiver = cooled ? (; capacity, cooling_power = capacity) : nothing
        run = advance(source(1, variable_dt, receiver), 1 / 4, 1 / 4, 1 / 4, 1 / 4)
        state = H._checkpoint_state(run...)
        # Only the first population carries weight. It kicks at zero and
        # at one. The second kicks every quarter and carries no weight.
        @test iszero(state.ledger.last.energy)
        if cooled
            @test state.receiver_history.after.released == 3capacity / 4
            # A variable first interval of 1/2 + 2^-54 does not fit Float64.
            shift = capacity * (1 // 4 + (variable_dt ? Q(2)^-54 : 0))
            change(key) = put(x -> x - shift, :receiver_history, key, :released)
            bad = (change(:before) ∘ change(:after))(state)
            message = "cooling differs from its kick calendar"
        else
            bad = (put(raise, :ledger, :total, :energy) ∘ put(Q(1), :ledger, :last, :energy))(state)
            message = "without an active due kick"
        end
        # The destination has the opposite weight assignment.
        dest = source(2, variable_dt, receiver)
        step!(dest...)
        check_rejected(() -> H._restore_checkpoint_state!(dest..., bad), message, dest...)
        H._restore_checkpoint_state!(dest..., state)
        step!(run...)
        step!(dest...)
        @test isempty(differences(saved_state(run...), saved_state(dest...)))
    end
end

@testset "Dry steps cannot create more room for an earlier deposit" begin
    # Kicks at zero and 3/8 are the only ones before time 1. A tank
    # emptied by either of the next two intervals cannot refill then.
    capacity = Q(2)^-20
    function delayed()
        calendar = (; species_dt = [3 / 8, 0], event_budget = 16)
        receiver = (; capacity, cooling_power = 3capacity)
        st, sets = beam(calendar; variable_dt = false, receiver)
        step!(st, sets)
        set_empic_schedule!(st; species_dt = [1.0, 0])
        return advance((st, sets), 1 / 4, 1 / 4, 1 / 4)
    end
    function excess(state)
        # At most 3/4 tank can be released before the second deposit.
        # Add 1/4 to both sums while leaving the empty inventory intact.
        for endpoint in (:before, :after)
            path = (:receiver_history, endpoint)
            state = put(x -> x + capacity / 4, path..., :released)(state)
            state = put(x -> x + capacity / 4, path..., :absorbed, :energy)(state)
        end
        return state
    end
    receipt = radiation_ledger(first(delayed())).receiver.total
    @test receipt.absorbed.energy == receipt.released == 7capacity / 4
    check_restart(delayed, step!; refused = ["collection differs from its kick calendar" => excess])
end

@testset "Cooling and collection respect the earlier kick calendar" begin
    capacity = Q(2)^-20
    receiver = (; capacity, cooling_power = capacity)
    calendar = (; species_dt = [1.0, 0], event_budget = 16)
    # The kick at zero fills the receiver. No other kick occurs before
    # t = 1. Shift both totals together so the latest transfer still agrees.
    function both(change, path...)
        return put(change, :receiver_history, :after, path...) ∘
               put(change, :receiver_history, :before, path...)
    end
    extra = both(x -> x + capacity / 16, :absorbed, :energy)
    impulse = both(p -> (p[1] + 1, p[2], p[3]), :absorbed, :momentum)
    cooling = both(x -> x + capacity / 24, :released)
    momentum_error = "momentum differs from the incident share"
    calendar_error = "cooling differs from its kick calendar"
    duration_error = "cooling differs from its durations"
    check_restart(
        () -> beam(calendar; variable_dt = false, receiver),
        (run...) -> advance(run, 1 / 4, 1 / 4, 1 / 4);
        refused = [momentum_error => impulse, calendar_error => extra],
    )
    # At step three the extra cooling would require 1/8 + 1/24 = 1/6
    # for the second duration. At step four it changes the first one.
    fresh() = beam(calendar; receiver)
    check_restart(
        fresh,
        (run...) -> advance(run, 1 / 4, 1 / 8, 1 / 16);
        refused = [momentum_error => impulse, duration_error => cooling],
    )
    check_restart(
        fresh,
        (run...) -> advance(run, 1 / 4, 1 / 8, 1 / 16, 1 / 16);
        refused = [calendar_error => cooling],
    )
    # Two kicks, at 0 and 3/16, both occurred in the first interval.
    # Saturation used the entire cumulative collection.
    early = (; species_dt = [3 / 16, 0], event_budget = 16)
    excess = both(x -> x + capacity / 32, :absorbed, :energy)
    check_restart(
        () -> beam(early; receiver),
        (run...) -> advance(run, 1 / 4, 1 / 16, 1 / 32);
        refused = [
            momentum_error => impulse,
            "collection differs from its kick calendar" => excess,
        ],
    )
    # A second kick at exactly 1/4 can refill the entire cooled amount.
    boundary = (; species_dt = [1 / 4, 0], event_budget = 16)
    refilled = advance(beam(boundary; receiver), 1 / 4, 1 / 16, 1 / 32)
    @test H._checkpoint_state(refilled...).receiver_history.before.absorbed.energy ==
          17capacity / 16
    st, sets = advance(fresh(), 1 / 4, 1 / 8, 1 / 16)
    @test radiation_ledger(st).receiver.stored_energy == 13capacity / 16
    saved = H._checkpoint_state(st, sets)
    st.receiver_history = cooling(saved).receiver_history
    for call in (ledger, observed, electromagnetic_diagnostics, H._checkpoint_state, step!)
        @test_throws duration_error call(st, sets)
        @test !st.busy[] && st.source_clock == saved.source_clock
    end
    st.receiver_history = saved.receiver_history
    step!(st, sets, 1 / 2)
    @test radiation_ledger(st).receiver.stored_energy == 5capacity / 16

    # A kick at 3/8 can fill the second interval but the third must cool
    # by at least a quarter tank if the opening of the fourth is that full.
    # Rebuild the latest transfer so its replay cannot reveal the edit.
    function replay(state, before)
        after = H._empic_receiver_advance(
            state.receiver,
            before,
            state.ledger.last,
            Q(state.inner.last_dt),
        )
        return merge(state, (; receiver_history = (; before, after)))
    end
    function shortfall(state)
        before = state.receiver_history.before
        return replay(state, merge(before, (; released = before.released - capacity / 16)))
    end
    # A loss to saturation forces one of the first two intervals to
    # finish full. Saturation in interval two would leave 12/16 after
    # the dry third interval. Earlier saturation costs at least 8/16
    # in cooling. This edit leaves 11/16 and claims only 7/16 cooled.
    function earlier(state)
        opening = state.receiver_history.before
        absorbed = merge(opening.absorbed, (; energy = 18capacity / 16))
        return replay(state, (; absorbed, released = 7capacity / 16))
    end
    fast = (; species_dt = [3 / 8, 0], event_budget = 16)
    check_restart(
        () -> beam(fast; variable_dt = false, receiver),
        (run...) -> advance(run, 1 / 4, 1 / 4, 1 / 4, 1 / 4);
        refused = [calendar_error => shortfall, calendar_error => earlier],
    )

    # Even without a kick calendar, loss to saturation followed by
    # partial depletion after exactly two steps identifies the durations.
    for options in ((; n_sub = 2), FULL_TIME)
        model() = beam(options; receiver)
        run = advance(model(), 1 / 4, 1 / 8, 1 / 16)
        state = H._checkpoint_state(run...)
        old = state.receiver_history.before
        before = (absorbed = merge(old.absorbed, (; energy = capacity)), released = capacity / 6)
        damaged = replay(state, before)
        destination = model()
        check_rejected(
            () -> H._restore_checkpoint_state!(destination..., damaged),
            duration_error,
            destination...,
        )
    end
    # A single deposit followed by dry intervals requires cooling for
    # a whole number of fixed steps or an admissible variable duration.
    for variable_dt in (false, true)
        run = advance(beam((;); variable_dt, receiver), 1 / 4, 1 / 4, 1 / 4, 1 / 4)
        state = H._checkpoint_state(run...)
        incident = H._empic_radiation_difference(state.ledger.total, state.ledger.last)
        momentum = map(p -> p * capacity / incident.energy, incident.momentum)
        absorbed = (; energy = capacity, momentum)
        released = capacity * (variable_dt ? 1 // 3 : 3 // 8)
        damaged = replay(state, (; absorbed, released))
        check_rejected(() -> H._restore_checkpoint_state!(run..., damaged), duration_error, run...)
        if variable_dt
            # Three prior intervals leave either one interval up to the
            # single deposit or one after it. Neither sum fits Float64.
            dry = Q(1) / 8 + Q(2)^-100
            for part in (dry, Q(3) / 4 - dry)
                @test Q(Float64(part)) != part
            end
            damaged = deepcopy(replay(state, (; absorbed, released = capacity * dry)))
            check_rejected(
                () -> H._restore_checkpoint_state!(run..., damaged),
                duration_error,
                run...,
            )
        end
    end
end

@testset "Invalid input and altered models are rejected" begin
    electrons, ions = species = last(beam())
    neutral = particles((0, 0, 0); q = 0)
    views = map(species) do ps
        x = map(array -> view(array, :), ps.x)
        return ParticleSet{1,Float64}(x, ps.v, ps.weight, ps.id, ps.tag, ps.q, ps.m)
    end
    huge, tiny = typemax(Int), big"1e-400"
    # The stepper can receive another list, or a model that was edited before.
    function build(
        sets = species;
        list = sets,
        edit! = identity,
        K = (1, 0),
        dt = 1 / 4,
        receiver = nothing,
        options...,
    )
        return function ()
            inner = EMPIC(grid(), sets; relativistic = true, mobile = [true, false], options...)
            edit!(inner)
            source = (; radiation_coefficients = K, radiation_receiver = receiver)
            return RadiatingEMPICStepper(inner, list; dt, source...)
        end
    end
    function share!(inner)
        staged = init_empic!(inner, species).collection.staged
        staged[1].x = staged[2].x
    end
    check_inputs(
        "requires a supported relativistic collection" => build(; relativistic = false),
        "requires neutrality=:require" => build(; neutrality = :neutralize),
        "species must be a typed vector" => build(; list = [1, 2]),
        "ordinary Vector particle storage" => build(views),
        "timestep history is inconsistent" => build(; edit! = inner -> inner.last_dt[] = 1),
        "before advancing its inner state" =>
            build(; edit! = inner -> step_empic!(init_empic!(inner, species), species, 1 / 4)),
        "candidate arrays must be independent" => build(; edit! = share!),
        "dt must be finite and positive" => build(; dt = 0),
        "dt/n_sub must be positive" => build(; dt = 2floatmin(), n_sub = huge),
        "one coefficient per population" => build(; K = (1,)),
        "coefficients must be finite and nonnegative" => build(; K = (-1, 0)),
        "must survive precision conversion" => build(; K = (tiny, 0)),
        "require a zero radiation coefficient" => build(; K = (1, 1)),
        "require a zero radiation coefficient" =>
            build([neutral, ions]; background_charge = -DENSITY),
        "needs capacity" => build(; receiver = (; fraction = 1)),
        "fraction must be at most one" => build(; receiver = (; capacity = 1, fraction = 2)),
        "capacity must be finite and nonnegative" => build(; receiver = (; capacity = -1)),
    )
    receiver = build(; receiver = (; capacity = 1))().receiver
    @test receiver == (fraction = 1, capacity = 1, cooling_power = 0)

    # Edit a new model, then advance it.
    function after(edit!; act! = (st, sets) -> step!(st, sets, 1 / 4), model = beam)
        return function ()
            st, sets = model()
            edit!(st, sets)
            return act!(st, sets)
        end
    end
    act(act!; model = beam) = after((st, sets) -> nothing; act!, model)
    fixed(options = (;)) = beam(options; variable_dt = false)
    # Each operation compares the model with the original one and with its last boundary.
    regrid(st, _) = st.inner.g = grid()
    shift(st, _) = st.source_clock = (1.0, 1)
    readings = (electromagnetic_diagnostics, H._checkpoint_state)
    for act! in (init!, step!, schedule!, readings...)
        check_inputs("grid is fixed" => after(regrid; act!))
    end
    for act! in (step!, schedule!, ledger, observed, readings...)
        check_inputs("source and field clocks differ" => after(shift; act!))
    end
    check_inputs(
        "field substep count is fixed" => after((st, _) -> st.inner.n_sub = 2; act! = init!),
        "field substep count is fixed" => after((st, _) -> st.inner.n_sub = 2; act! = ledger),
        "EMPIC c must be finite" => after((st, _) -> st.inner.c = NaN),
        "field configuration is fixed" => after((st, _) -> st.inner.c = 3),
        "mobility is fixed" => after((st, _) -> st.inner.collection.mobile[2] = true),
        "species must be a typed vector" => act((st, _) -> step!(st, [1, 2])),
        "population count is fixed" => act((st, sets) -> step!(st, sets[1:1])),
        "owners and counts are fixed" => act((st, sets) -> step!(st, deepcopy(sets))),
        "owners and counts are fixed" => act((st, sets) -> H._checkpoint_state(st, deepcopy(sets))),
        "membership/order changed" =>
            after((st, _) -> reverse!(st.inner.collection.owners); act! = ledger),
        "charges and masses are fixed" => after((_, sets) -> sets[2].m = 2),
        "candidate arrays must be independent" => after() do st, _
            midpoints = st.inner.collection.midpoints
            midpoints[2] = midpoints[1]
        end,
        "must not alias other solver storage" =>
            after((st, _) -> st.inner.collection.staged[1].x = (st.inner.E[1],)),
        # The first ID, 1, also says that only the first population moves.
        "must not alias mobility storage" =>
            after((st, sets) -> st.inner.collection.mobile.chunks = sets[1].id),
        "physical fields must be finite" => after((st, _) -> fill!(st.inner.E[1], NaN)),
        "timestep history is inconsistent" => after((st, _) -> st.inner.last_dt[] = 1),
        "invalid variable radiating EMPIC phase" => after((st, _) -> st.source_phase = nothing),
        "phase must start at zero" =>
            after((st, _) -> st.source_phase = (; st.source_phase..., public_before = 1.0)),
        "has an unexpected variable clock" =>
            after((st, _) -> st.source_phase = first(beam()).source_phase; model = fixed),
        "unexpected radiation receiver history" =>
            after((st, _) -> st.receiver_history = first(received()).receiver_history),
        "initial radiation receiver must be empty" => after(; model = received) do st, _
            total = merge(st.receiver_history.after, (; released = Q(1)))
            st.receiver_history = (; st.receiver_history.before, after = total)
        end,
        "full-time source coefficients changed" => after(
            (st, _) -> st.inner.collection.schedule.radiation = (1.0, 0.0);
            act! = init!,
            model = () -> beam(FULL_TIME),
        ),
        "gathered fields must be finite" => act() do st, sets
            stage = step!(st, sets).inner.collection.stage
            stage.Ep[1][1] = NaN
            return H._empic_radiate_gathered!(stage, sets[1], 1 / 4, DRAG)
        end,
        # Twice this number of steps does not fit an Int.
        "overflowed for type Int64" => act(; model = () -> fixed((; n_sub = 2))) do st, sets
            step!(st, sets)
            st.inner.step[] = typemax(Int) ÷ 2
            st.source_clock = (st.inner.time[], st.inner.step[])
            return step!(st, sets)
        end,
        "requires its fixed timestep" => act((st, sets) -> step!(st, sets, 1 / 8); model = fixed),
        "must survive precision conversion" => act((st, sets) -> step!(st, sets, tiny)),
        "require a scheduled collection" => act(schedule!),
        "initialize radiating EMPIC before use" => () -> step!(build()(), species),
        "initialize radiating EMPIC before use" => () -> H._checkpoint_state(build()(), species),
    )
    without_subnormals() do
        @test_throws "nearest rounding and gradual underflow" build()()
    end
end

@testset "Staggered heat and release use only the denominators of the configured rates" begin
    capacity = Q(2)^-20
    for variable_dt in (false, true), event in (false, true)
        options = event ? (; species_dt = [1 / 4, 0], event_budget = 16) : (;)
        cfg = (; capacity, fraction = 3 // 4, cooling_power = capacity)
        run = beam(options; variable_dt, receiver = cfg)
        for i = 1:4
            if i == 3 && event
                set_empic_schedule!(first(run); species_dt = [1.0, 0])
            end
            step!(run...)
        end
        s = H._checkpoint_state(run...)
        before = s.receiver_history.before
        @test before.absorbed.energy == 3capacity / 2
        @test before.released == capacity / 2
        # A twelfth cannot arise from any earlier sequence of these
        # binary rates, even when the last addition and release replay.
        for cool in (true, false)
            prior = put(x -> x - capacity / 12, :absorbed, :energy)(before)
            cool && (prior = put(x -> x - capacity / 12, :released)(prior))
            after = H._empic_receiver_advance(s.receiver, prior, s.ledger.last, Q(1 // 4))
            bad = (; s..., receiver_history = (; before = prior, after))
            check_rejected(
                () -> H._restore_checkpoint_state!(run..., bad),
                "radiation receiver totals",
                run...,
            )
        end
        # A configured rational capacity and cooling rate can legitimately
        # introduce two distinct odd factors into a staggered history.
        arbitrary = (; capacity = capacity / 3, fraction = 5 // 7, cooling_power = capacity / 5)
        good = beam(options; variable_dt, receiver = arbitrary)
        for _ = 1:4
            step!(good...)
        end
        saved = H._checkpoint_state(good...)
        @test !ispow2(denominator(saved.receiver_history.before.absorbed.energy))
        dest = beam(options; variable_dt, receiver = arbitrary)
        H._restore_checkpoint_state!(dest..., saved)
        step!(good...)
        step!(dest...)
        @test isempty(differences(saved_state(good...), saved_state(dest...)))
    end
end
