# Locks, checkpoints and invalid input of the model for particles that lose momentum by
# radiation.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/radiating_empic.jl")

# A list of populations that notes whether its model is locked while it is read.
struct Watched{P} <: AbstractVector{P}
    species::Vector{P}
    model::RadiatingEMPICStepper
    locked::Vector{Bool}
end
Base.size(list::Watched) = size(list.species)
function Base.getindex(list::Watched, i::Int)
    push!(list.locked, list.model.busy[])
    return list.species[i]
end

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
        electromagnetic_diagnostics,
        (st, sets) -> radiation_ledger(st),
        (st, sets) -> radiation_ledger(identity, st),
        (st, sets) -> set_empic_schedule!(st; species_stride = [1, 0]),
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
    for (options, fixed, variable) in SCHEMAS, variable_dt in (false, true), stored in (0, 1)
        receiver = stored == 1 ? (; capacity = 1) : nothing
        runs = [beam(options; variable_dt, receiver) for _ = 1:2]
        step!(first(runs)...)
        state = H._checkpoint_state(first(runs)...)
        policy, number = variable_dt ? variable : fixed
        @test (state.source_policy, state.schema_version) == (policy, number + 6stored)
        H._restore_checkpoint_state!(last(runs)..., deepcopy(state))
        a, b = map(runs) do run
            step!(run...)
            return contents(H._checkpoint_state(run...))
        end
        @test isempty(differences(a, b))
    end
end

# Replace one entry of nested named tuples.
damage(value, name, rest...) = state -> merge(
    state,
    (; name => isempty(rest) ? value : damage(value, rest...)(state[name])),
)
all_of(changes...) = state -> foldl((s, change) -> change(s), changes; init = state)
populations(change) = state -> damage(map(change, state.inner.species), :inner, :species)(state)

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
            "checkpoint schema or source phase" => damage(1, :schema_version),
            "source configuration differs" => damage(1 / 8, :dt),
            "requires its matching relativistic model" => damage(2.0, :inner, :c),
            "source and field clocks differ" => damage(late, :source_clock),
            "fixed macro timestep history" => damage(1 / 8, :inner, :last_dt),
            "fixed field timestep history" => damage(1 / 32, :inner, :last_sub_dt),
            "differs from the fixed field interval count" =>
                all_of(damage(late, :source_clock), damage(first(late), :inner, :time)),
            "invalid radiating EMPIC ledger" => damage(nothing, :ledger),
            "invalid radiating EMPIC transfer" => damage(Q(-1), :ledger, :last, :energy),
            "cumulative transfer differs" => damage(Q(1), :ledger, :last, :energy),
            "receiver configuration differs" => damage(Q(1), :receiver, :capacity),
            "needs exact opening and closing" => damage(nothing, :receiver_history),
            "opening inventory is inconsistent" =>
                damage(Q(1), :receiver_history, :before, :released),
            "momentum differs from the incident share" =>
                damage((Q(1), Q(0), Q(0)), :receiver_history, :before, :absorbed, :momentum),
            "cooling and absorption do not replay" =>
                damage(Q(1), :receiver_history, :after, :released),
            "requires matching counts and q/m" => populations(p -> merge(p, (; m = 2.0))),
            "requires ordinary particle vectors" =>
                populations(p -> merge(p, (; weight = view(p.weight, :)))),
            "requires ordinary field arrays" => state ->
                damage(view(state.inner.fields.rho_n, :), :inner, :fields, :rho_n)(state),
        ],
    )
    # The state holds no kick of the electrons since the last boundary.
    check_restart(
        () -> advance(beam(SCHEDULES.calendar), 1 / 4),
        (run...) -> advance(run, 1 / 8);
        refused = [
            "cannot match its accepted macro phase" => damage(1.0, :source_phase, :public_before),
            "cannot match its accepted macro phase" => damage(0.0, :source_phase, :public_before),
            "differs from its exact event calendar" =>
                damage(Q(1), :source_phase, :exact_after),
            "drag work without an active due kick" =>
                state -> damage(state.ledger.total, :ledger, :last)(state),
        ],
    )
    check_restart(
        () -> beam(FULL_TIME),
        (run...) -> advance(run, 1 / 8);
        refused = [
            "duration policy differs" => damage(false, :variable_dt),
            "configuration or ledger differs" => damage(Q(1), :ledger, :total, :energy),
            "full-time source clock differs" => damage(Q(1), :source_phase, :exact_after),
        ],
    )

    function refuse(message, model, saved, changes...)
        state = all_of(changes...)(H._checkpoint_state(saved...))
        check_rejected(() -> H._restore_checkpoint_state!(model..., state), message, model...)
    end
    refuse(
        "differs from its actual field intervals",
        beam(),
        advance(beam(), 1 / 4),
        damage(Q(1), :source_phase, :exact_after),
    )
    refuse(
        "inactive radiating EMPIC ledger must be zero",
        beam(; drag = 0),
        advance(beam(; drag = 0), 1 / 4),
        damage(Q(1), :ledger, :total, :energy),
    )
    # The steps of a run with a variable step do not fit a model with a fixed one.
    refuse(
        "exact event time differs from its macro count",
        beam(SCHEDULES.calendar; variable_dt = false),
        advance(beam(SCHEDULES.calendar), 1 / 8, 1 / 4),
        damage(3, :schema_version),
        damage(CALENDAR, :source_policy),
        state -> Base.structdiff(state, (; source_phase = 0)),
    )
    refuse(
        "full-time clock differs from its fixed macro phase",
        beam(FULL_TIME; variable_dt = false),
        advance(beam(FULL_TIME), 1 / 8),
        damage(false, :variable_dt),
        damage(nothing, :source_phase),
    )
    # A receiver has nothing to release before the second step, even if the first one fills it.
    capacity, released = Q(2)^-20, Q(2)^-30
    refuse(
        "energy differs from the integrated loss",
        received(; capacity),
        advance(received(; capacity), 1 / 16, 1 / 16),
        damage(capacity + released, :receiver_history, :before, :absorbed, :energy),
        damage(released, :receiver_history, :before, :released),
    )
end

@testset "Invalid input and altered models are rejected" begin
    electrons, ions = species = last(beam())
    neutral = particles((0, 0, 0); q = 0)
    views = map(species) do ps
        x = map(array -> view(array, :), ps.x)
        return ParticleSet{1,Float64}(x, ps.v, ps.weight, ps.id, ps.tag, ps.q, ps.m)
    end
    huge, tiny = typemax(Int), big"1e-400"
    function build(sets = species; K = (1, 0), dt = 1 / 4, receiver = nothing, options...)
        return function ()
            inner = EMPIC(grid(), sets; relativistic = true, mobile = [true, false], options...)
            source = (; radiation_coefficients = K, radiation_receiver = receiver)
            return RadiatingEMPICStepper(inner, sets; dt, source...)
        end
    end
    function advanced()
        inner = EMPIC(grid(), species; relativistic = true, mobile = [true, false])
        step_empic!(init_empic!(inner, species), species, 1 / 4)
        return RadiatingEMPICStepper(inner, species; dt = 1 / 4, radiation_coefficients = (1, 0))
    end
    check_inputs(
        "requires a supported relativistic collection" => build(; relativistic = false),
        "requires neutrality=:require" => build(; neutrality = :neutralize),
        "ordinary Vector particle storage" => build(views),
        "before advancing its inner state" => advanced,
        "dt must be finite and positive" => build(; dt = 0),
        "dt/n_sub must be positive" => build(; dt = 2floatmin(), n_sub = huge),
        "one coefficient per population" => build(; K = (1,)),
        "coefficients must be finite and nonnegative" => build(; K = (-1, 0)),
        "must survive precision conversion" => build(; K = (tiny, 0)),
        "require a zero radiation coefficient" => build(; K = (1, 1)),
        "require a zero radiation coefficient" =>
            build([neutral, ions]; background_charge = -1 / 4),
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
    check_inputs(
        "grid is fixed" => after((st, _) -> st.inner.g = grid()),
        "field substep count is fixed" => after((st, _) -> st.inner.n_sub = 2),
        "field substep count is fixed" =>
            after((st, _) -> st.inner.n_sub = 2; act! = (st, _) -> radiation_ledger(st)),
        "EMPIC c must be finite" => after((st, _) -> st.inner.c = NaN),
        "field configuration is fixed" => after((st, _) -> st.inner.c = 3),
        "mobility is fixed" => after((st, _) -> st.inner.collection.mobile[2] = true),
        "species must be a typed vector" => act((st, _) -> step!(st, [1, 2])),
        "population count is fixed" => act((st, sets) -> step!(st, sets[1:1])),
        "owners and counts are fixed" => act((st, sets) -> step!(st, deepcopy(sets))),
        "owners and counts are fixed" =>
            act((st, sets) -> H._checkpoint_state(st, deepcopy(sets))),
        "charges and masses are fixed" => after((_, sets) -> sets[2].m = 2),
        "candidate arrays must be independent" => after() do st, _
            staged = st.inner.collection.staged
            staged[1].x = staged[2].x
        end,
        "candidate arrays must be independent" => after() do st, _
            midpoints = st.inner.collection.midpoints
            midpoints[2] = midpoints[1]
        end,
        "must not alias other solver storage" =>
            after((st, _) -> st.inner.collection.staged[1].x = (st.inner.E[1],)),
        "timestep history is inconsistent" => after((st, _) -> st.inner.last_dt[] = 1),
        "source and field clocks differ" => after((st, _) -> st.source_clock = (1.0, 1)),
        "source and field clocks differ" =>
            after((st, _) -> st.source_clock = (1.0, 1); act! = H._checkpoint_state),
        "invalid variable radiating EMPIC phase" => after((st, _) -> st.source_phase = nothing),
        "phase must start at zero" =>
            after((st, _) -> st.source_phase = (; st.source_phase..., public_before = 1.0)),
        "has an unexpected variable clock" =>
            after((st, _) -> st.source_phase = first(beam()).source_phase; model = fixed),
        "unexpected radiation receiver history" =>
            after((st, _) -> st.receiver_history = first(received()).receiver_history),
        "initial radiation receiver must be empty" =>
            after(; model = received) do st, _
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
        "require a scheduled collection" =>
            act((st, _) -> set_empic_schedule!(st; species_stride = [1, 0])),
        "initialize radiating EMPIC before use" => () -> step!(build()(), species),
        "initialize radiating EMPIC before use" => () -> H._checkpoint_state(build()(), species),
    )
    without_subnormals() do
        @test_throws "nearest rounding and gradual underflow" build()()
    end
end
