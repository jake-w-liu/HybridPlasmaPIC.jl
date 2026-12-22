# Relativistic particles that lose momentum by radiation while they drive the electromagnetic
# field, the ledger of this loss and a receiver that stores a part of it.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const Q = Rational{BigInt}
grid() = FourierGrid((4,), (4.0,))

function particles(v; q, m = 1)
    ps = ParticleSet{1,Float64}(4; q, m)
    ps.x[1] .= 0.5:3.5
    foreach((out, a) -> out .= a, ps.v, v)
    ps.weight .= 1 / 4
    return ps
end

# Uniform electrons move in the plane across a uniform B, and fixed ions balance their charge.
# With v = v_x + i*v_y the product v x B is -i*B*v.
const C, B, DRAG, DENSITY = 2.0, 1.5, 1 / 8, 1 / 4
const START, SEED = 0.9 - 0.6im, 0.25 + 0.125im
force(v, E) = E - im * B * v
gamma(u) = sqrt(1 + abs2(u) / C^2)
invariant(v, E) = abs2(force(v, E)) - real(conj(v) * E)^2 / C^2

function beam(options = (;); drag = DRAG, variable_dt = true)
    species = [particles((reim(START)..., 0); q = -1), particles((0, 0, 0); q = 1)]
    mobile, relativistic = [true, false], true
    inner = EMPIC(grid(), species; c = C, mobile, relativistic, options...)
    foreach(fill!, (inner.E[1], inner.E[2], inner.B[3]), (reim(SEED)..., B))
    dt, radiation_coefficients = 1 / 4, (drag, 0)
    st = RadiatingEMPICStepper(inner, species; dt, radiation_coefficients, variable_dt)
    return init!(st, species), species
end
velocity(ps) = ps.v[1] .+ im .* ps.v[2]
electric(st) = st.inner.E[1] .+ im .* st.inner.E[2]
largest(f) = maximum(abs, f)
loss(transfer) = Float64(transfer.energy), Float64(transfer.momentum[1])

# A kick is half of the electric impulse, a rotation about B and the other half. It connects
# the middle of the last interval to the middle of the next one. The model moves the loaded
# velocity back to the middle of the first interval. After its kick the momentum u decays at
# the constant rate K*gamma*chi^2, and this drag starts at the loading.
function replay(kicks, finish, drag)
    v, E, energy, momentum = START, SEED, 0.0, 0.0im
    previous = last(first(kicks))
    u = START / sqrt(1 - abs2(START) / C^2) + previous / 2 * force(START, SEED)
    for (k, (time, interval)) in enumerate(kicks)
        time < finish || break
        duration = (previous + interval) / 2
        w = u - duration / 2 * E
        u = w * cis(2atan(duration / 2 * B / gamma(w))) - duration / 2 * E
        before, v = gamma(u), u / gamma(u)
        cooled = k == 1 ? duration / 2 : duration
        kept = exp(-drag * cooled * before * invariant(v, E))
        momentum += (1 - kept) * u
        u *= kept
        energy += C^2 * (before - gamma(u))
        v = u / gamma(u)
        stop = k < length(kicks) ? min(first(kicks[k+1]), finish) : finish
        E += DENSITY * v * (stop - time)
        previous = interval
    end
    return v, E, energy, momentum
end

# The steps 1/4, 1/8 and 1/8 have two field intervals each. Every kick has a time and an
# interval. From the second step on, the electrons with strides take every field interval.
const SCHEDULES = (
    common = (;),
    strides = (; species_stride = [2, 0]),
    calendar = (; species_dt = [3 / 16, 0], event_budget = 16),
)
const SHORT = [(1 / 4 + k / 16, 1 / 16) for k = 0:3]
const KICKS = (
    common = vcat([(0.0, 1 / 8), (1 / 8, 1 / 8)], SHORT),
    strides = vcat([(0.0, 1 / 4)], SHORT),
    calendar = [(0.0, 3 / 16), (3 / 16, 3 / 16), (3 / 8, 3 / 16)],
)
# The schedule, the coefficient K and whether the length of the step may change.
const CASES = [
    (:common, 0, true),
    (:common, DRAG, true),
    (:strides, DRAG, true),
    (:calendar, DRAG, true),
    (:calendar, DRAG, false),
]

@testset "The kicked and cooled electrons drive the field" begin
    @testset "$kind, K = $drag, $variable_dt" for (kind, drag, variable_dt) in CASES
        st, species = beam((; n_sub = 2, SCHEDULES[kind]...); drag, variable_dt)
        before, time = radiation_ledger(st), 0.0
        for (step, h) in enumerate(variable_dt ? (1 / 4, 1 / 8, 1 / 8) : (1 / 4, 1 / 4))
            step == 2 && kind === :strides && set_empic_schedule!(st; species_stride = [1, 0])
            step!(st, species, h)
            time += h
            v, E, energy, momentum = replay(KICKS[kind], time, drag)
            @test largest(velocity(species[1]) .- v) <= 1e-14
            @test largest(electric(st) .- E) <= 1e-14
            ledger = radiation_ledger(st)
            @test all(isapprox.(loss(ledger.total), (energy, real(momentum)); atol = 1e-14))
            @test Float64(ledger.total.momentum[2]) ≈ imag(momentum) atol = 1e-14
            @test ledger.total.energy - before.total.energy == ledger.last.energy
            @test ledger.total.momentum .- before.total.momentum == ledger.last.momentum
            quiet = iszero(drag) || !any(kick -> time - h <= first(kick) < time, KICKS[kind])
            @test iszero(ledger.last.energy) == quiet

            snapshot = radiation_ledger(identity, st)
            phase = (public_before = time - h, exact_before = Q(time - h), exact_after = Q(time))
            variable_dt || (phase = nothing)
            @test snapshot.source_clock == (time, step) && snapshot.source_phase == phase
            report = electromagnetic_diagnostics(st, species)
            @test snapshot.radiation == report.radiation == ledger
            @test report.source_clock == (time, step)
            @test get(report, :source_phase, nothing) == phase
            before = ledger
        end
    end
end

const TOLERANCE = (x = 1 / 2, v = 1 / 2, E = 1 / 2, B = 1 / 2, clock = 1e-13)
const CONTROL = (
    pair = :projected_euler_heun_v1,
    metric = :component_max_v1,
    domain = :cic_tsc_continuous_v1,
    atol = TOLERANCE,
    rtol = map(zero, TOLERANCE),
    h_min = 1 / 128,
    h_max = 1 / 4,
    max_trials = 64,
    max_force_evals = 1000,
    max_deposits = 10_000,
    max_fft_calls = 10_000,
    max_report_cells = 1_000_000,
)
const FULL_TIME = (; species_dt = [1 / 4, 0], event_budget = 16, error_control = CONTROL)

@testset "Both stages of Heun's method include the drag" begin
    # With s = 1 - v^2/c^2 the momentum loses K*chi^2*v/s and the energy K*chi^2*v^2/s.
    s(v) = 1 - abs2(v) / C^2
    drag(v, E) = DRAG * invariant(v, E)
    rate(v, E) = sqrt(s(v)) * (-force(v, E) + (real(conj(v) * E) / C^2 - drag(v, E)) * v)
    lost(v, E) = drag(v, E) / s(v) .* (abs2(v), real(v))
    for variable_dt in (true, false)
        st, species = beam(FULL_TIME; variable_dt)
        v, E, total = START, SEED, (0.0, 0.0)
        for h in (1 / 4, variable_dt ? 1 / 8 : 1 / 4)
            step!(st, species, h)
            w, F = v + h * rate(v, E), E + h * DENSITY * v
            total = total .+ h / 2 .* (lost(v, E) .+ lost(w, F))
            v, E = v + h / 2 * (rate(v, E) + rate(w, F)), E + h / 2 * DENSITY * (v + w)
            @test largest(velocity(species[1]) .- v) <= 1e-14
            @test largest(electric(st) .- E) <= 1e-14
            @test all(isapprox.(loss(radiation_ledger(st).total), total; atol = 1e-14))
        end
    end
end

# Electrons and ions in a wave of B. They lose energy into a receiver of finite capacity.
function received()
    electrons = particles((0.5, [0.25, -0.25, 0.25, -0.25], 0); q = -1)
    species = [electrons, particles((0, 0.5, 0.25); q = 1)]
    inner = EMPIC(grid(), species; relativistic = true, c = 1)
    inner.B[3] .= [1.25, 1.0, 0.75, 1.0]
    radiation_receiver = (capacity = 1 / 256, fraction = 3 / 4, cooling_power = 1 / 64)
    source = (; dt = 1 / 16, radiation_coefficients = (1 / 8, 1 / 4), radiation_receiver)
    return init!(RadiatingEMPICStepper(inner, species; source...), species), species
end

@testset "The receiver stores, cools and saturates exactly" begin
    st, species = received()
    history = [zero(Q)]
    for _ = 1:4
        step!(st, species)
        ledger = radiation_ledger(st)
        receipt = ledger.receiver.last
        released = min(history[end], 1 // 1024)
        absorbed = min(1 // 256 - history[end] + released, 3 // 4 * ledger.last.energy)
        push!(history, history[end] - released + absorbed)
        @test receipt.released == released && receipt.absorbed.energy == absorbed
        @test ledger.receiver.stored_energy == history[end]
        @test receipt.absorbed.momentum == absorbed / ledger.last.energy .* ledger.last.momentum
        @test receipt.escaped.momentum == ledger.last.momentum .- receipt.absorbed.momentum
        @test receipt.escaped.energy == ledger.last.energy - absorbed
    end
    @test 0 < history[2] < 1 // 256 && history[end] == 1 // 256
    total = radiation_ledger(st).receiver.total
    @test total.absorbed.energy - total.released == history[end]
end

# Replace one entry of nested named tuples.
damage(value, name, rest...) = state -> merge(
    state,
    (; name => isempty(rest) ? value : damage(value, rest...)(state[name])),
)
all_of(changes...) = state -> foldl((s, change) -> change(s), changes; init = state)

@testset "Restart, rejected steps and invalid input" begin
    late = (1 / 8, 1)
    check_restart(
        received,
        (st, species) -> step!(st, species);
        refused = [
            "missing required fields" => state -> Base.structdiff(state, (; ledger = 0)),
            "checkpoint schema or source phase" => damage(1, :schema_version),
            "source configuration differs" => damage(1 / 8, :dt),
            "requires its matching relativistic model" => damage(2.0, :inner, :c),
            "source and field clocks differ" => damage(late, :source_clock),
            "fixed macro timestep history" => damage(1 / 8, :inner, :last_dt),
            "fixed field timestep history" => damage(1 / 32, :inner, :last_sub_dt),
            "differs from the fixed field interval count" =>
                all_of(damage(late, :source_clock), damage(1 / 8, :inner, :time)),
            "invalid radiating EMPIC ledger" => damage(nothing, :ledger),
            "invalid radiating EMPIC transfer" => damage(Q(-1), :ledger, :last, :energy),
            "cumulative transfer differs" => damage(Q(1), :ledger, :last, :energy),
            "receiver configuration differs" => damage(Q(1), :receiver, :capacity),
            "needs exact opening and closing" => damage(nothing, :receiver_history),
            "opening inventory is inconsistent" =>
                damage(Q(1), :receiver_history, :before, :released),
            "cooling and absorption do not replay" =>
                damage(Q(1), :receiver_history, :after, :released),
        ],
    )
    # The state holds no kick of the electrons since the last boundary.
    function pausing()
        st, species = beam(SCHEDULES.calendar)
        return step!(st, species, 1 / 4), species
    end
    check_restart(
        pausing,
        (st, species) -> step!(st, species, 1 / 8);
        refused = [
            "cannot match its accepted macro phase" => damage(1.0, :source_phase, :public_before),
            "differs from its exact event calendar" =>
                damage(Q(1), :source_phase, :exact_after),
            "drag work without an active due kick" =>
                state -> damage(state.ledger.total, :ledger, :last)(state),
        ],
    )
    check_restart(
        () -> beam(FULL_TIME),
        (st, species) -> step!(st, species, 1 / 8);
        refused = [
            "duration policy differs" => damage(false, :variable_dt),
            "configuration or ledger differs" => damage(Q(1), :ledger, :total, :energy),
            "full-time source clock differs" => damage(Q(1), :source_phase, :exact_after),
        ],
    )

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

    # Edit a new model, then advance it.
    function after(edit!; act! = (st, sets) -> step!(st, sets, 1 / 4), options...)
        return function ()
            st, sets = beam(; options...)
            edit!(st, sets)
            return act!(st, sets)
        end
    end
    act(act!; options...) = after((st, sets) -> nothing; act!, options...)
    check_inputs(
        "concurrent or reentrant" => after((st, _) -> st.busy[] = true),
        "grid is fixed" => after((st, _) -> st.inner.g = grid()),
        "field substep count is fixed" => after((st, _) -> st.inner.n_sub = 2),
        "field configuration is fixed" => after((st, _) -> st.inner.c = 3),
        "mobility is fixed" => after((st, _) -> st.inner.collection.mobile[2] = true),
        "population count is fixed" => act((st, sets) -> step!(st, sets[1:1])),
        "owners and counts are fixed" => act((st, sets) -> step!(st, deepcopy(sets))),
        "charges and masses are fixed" => after((_, sets) -> sets[2].m = 2),
        "candidate arrays must be independent" => after() do st, _
            staged = st.inner.collection.staged
            staged[1].x = staged[2].x
        end,
        "must not alias other solver storage" =>
            after((st, _) -> st.inner.collection.staged[1].x = (st.inner.E[1],)),
        "source and field clocks differ" => after((st, _) -> st.source_clock = (1.0, 1)),
        "requires its fixed timestep" =>
            act((st, sets) -> step!(st, sets, 1 / 8); variable_dt = false),
        "must survive precision conversion" => act((st, sets) -> step!(st, sets, tiny)),
        "require a scheduled collection" =>
            act((st, _) -> set_empic_schedule!(st; species_stride = [1, 0])),
        "initialize radiating EMPIC before use" => () -> step!(build()(), species),
    )
end
