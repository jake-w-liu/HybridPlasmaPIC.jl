# Neutral gas with a drift and a temperature, for the whole box or for each cell. The reference
# draws a velocity of the gas for each electron and keeps the moments of the gas exactly.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
include("support/ionizing.jl")
include("../support/schedule_damage.jl")
include("../models/support/saved_states.jl")
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

# Mass, momentum and energy of `weight` atoms of mass `m`.
function gas(weight, u, thermal; m = 7 // 2)
    mass, velocity = Q(m) * Q(weight), Q.(collect(u))
    return [mass; mass .* velocity; Q(thermal) + mass * sum(abs2, velocity) / 2]
end
heat(g) = iszero(g[1]) ? Q(0) : g[5] - sum(abs2, g[2:4]) / 2g[1]
drift(g) = Tuple(Float64.(g[2:4] ./ g[1]))
thermal_speed(g) = Float64(sqrt(big(2 * heat(g) / 3g[1])))
row(r) = [r.mass; collect(r.momentum); r.energy]
near(a, b) = maximum(abs, a .- b) <= maximum(abs, b) / big(2)^100
total(rows) = reduce(+, rows; init = zeros(Q, 5))

"Electrons that ionize, with the velocity of the atom that each one meets."
function drawn(rng, electrons, dt, area, E_iz, density_and_gas)
    events = Tuple{Int,NTuple{3,Float64}}[]
    for p in eachindex(electrons.weight)
        density, g = density_and_gas(p)
        iszero(density) && continue
        u = iszero(heat(g)) ? drift(g) : drift(g) .+ thermal_speed(g) .* ntuple(_ -> randn(rng), 3)
        energy = Float64(sum(abs2, velocity(electrons, p) .- Q.(u)) / 4)
        energy > E_iz || continue
        rand(rng) < -expm1(-dt * density * area(energy) * 2sqrt(energy)) && push!(events, (p, u))
    end
    return events
end
debit(electrons, (p, u)) = gas(electrons.weight[p], u, 0)

@testset "Electrons ionize atoms of a gas, $name" for (name, thermal, options, supply, x) in (
    ("cold", 0, (;), 0, 0),
    ("warm", 30, (; neutral_velocity = (0.25, -0.5, 0.0)), 0, 0),
    (
        "warm with feed and exhaust",
        30,
        (;
            neutral_velocity = (0.25, -0.5, 0.0),
            neutral_feed = (rate = 256, velocity = (0, 1, 0), thermal_energy_per_neutral = 2),
            neutral_exhaust = 16,
        ),
        8,
        Q(1 // 2),
    ),
)
    dt, E_iz, section = 1 / 32, 1 / 16, table((0, 2), (1 / 4, 1 / 8))
    species = plasma(LINE, 40)
    before = moved(LINE, species, dt)
    settings = (; neutral_inventory = 20, neutral_thermal_energy = thermal, options...)
    run = started(LINE, species; cross_section = section, E_iz, settings...)
    fed = iszero(supply) ? zeros(Q, 5) : gas(supply, (0, 1, 0), 2supply)
    opening = gas(20, get(options, :neutral_velocity, (0.0, 0.0, 0.0)), thermal) .+ fed
    area(e) = e < 2 ? (1 - e / 4) / 4 : 1 / 8
    density = (20 + supply) / 0.5
    events = drawn(Xoshiro(3), before[1], dt, area, E_iz, p -> (density, opening))
    step!(run..., dt)
    @test 5 <= length(events) <= 35
    r = check_batch(run..., before, events, dt)
    d = electrostatic_diagnostics(run...).neutral_bath
    used = total(debit(before[1], event) for event in events)
    @test row(d.last.debit) == used && d.total == d.last
    @test d.last.primary_lab_loss == kinetic(before[1]) - kinetic(species[1], 1:40)
    @test d.last.primary_lab_loss == r.kinetic_loss + d.last.bath_work
    rest = opening .- used
    left = row(d.remaining)
    @test near(left, rest ./ (1 + x))
    if iszero(x)
        @test left == rest
    else
        @test row(d.feed.last) == fed && d.feed.total == d.feed.last
        @test left .+ row(d.exhaust.last) == rest && d.exhaust.total == d.exhaust.last
        @test (d.exhaust.last_exposure, d.exhaust.last_fraction) == (x, x / (1 + x))
        @test d.exhaust.last.weight == d.exhaust.last.mass / Q(7 // 2)
    end
    @test d.remaining.weight == left[1] / Q(7 // 2)
    @test d.remaining.thermal_energy == heat(left)
    @test d.remaining.bulk_velocity == drift(left)
    @test d.remaining.thermal_speed == thermal_speed(left)
    @test d.remaining.temperature_energy == 2 * heat(left) / (3 * d.remaining.weight)
end

@testset "Feed and exhaust change the gas between collisions, $name" for (name, start, options) in (
    (
        "drifting",
        (6.5, (0.3, -0.2, 0.1), 1.5),
        (; feed = (3, (1, 0, 0.7), 1 / 4), neutral_exhaust = PULSE),
    ),
    ("empty at the start", (0, (0, 0, 0), 0), (; feed = (PULSE, (1, 0, 0), 1 / 4))),
    ("cold", (6.5, (0.3, -0.2, 0.1), 0), (; neutral_exhaust = 8)),
)
    (weight, u, thermal), (; feed) = start, (; feed = nothing, options...)
    names = (:rate, :velocity, :thermal_energy_per_neutral)
    run = started(
        UNIT,
        together(UNIT, spread(2));
        cross_section = 0,
        E_iz = 1,
        neutral_inventory = weight,
        neutral_velocity = u,
        neutral_thermal_energy = thermal,
        neutral_feed = isnothing(feed) ? nothing : NamedTuple{names}(feed),
        neutral_exhaust = get(options, :neutral_exhaust, nothing),
    )
    initial = expected = gas(weight, u, thermal; m = 5)
    bath() = electrostatic_diagnostics(run...).neutral_bath
    @test isnothing(bath().remaining.bulk_velocity) == iszero(weight)
    for (k, dt) in enumerate(STEPS)
        step!(run..., dt)
        d = bath()
        ledger = initial
        if !isnothing(feed)
            fed(w) = gas(w, feed[2], w * Q(feed[3]); m = 5)
            expected = expected .+ fed(amount(feed[1], k))
            @test row(d.feed.last) == fed(amount(feed[1], k))
            @test row(d.feed.total) == fed(sum(amount(feed[1], l) for l = 1:k))
            ledger = ledger .+ row(d.feed.total)
        end
        if haskey(options, :neutral_exhaust)
            x = amount(options.neutral_exhaust, k)
            @test near(row(d.exhaust.last), expected .* x ./ (1 + x))
            expected = expected ./ (1 + x)
            ledger = ledger .- row(d.exhaust.total)
        end
        @test row(d.remaining) == ledger && near(ledger, expected)
        @test iszero(d.remaining.thermal_energy) == (name == "cold")
    end
end

@testset "The stored moments of a gas that cools without end stay short" begin
    # Each step keeps a sixteenth of the internal energy, and the cold feed replaces the mass.
    feed = (rate = 25, velocity = (0.25, 0, 0), thermal_energy_per_neutral = 0)
    options = (; neutral_inventory = 6.5, neutral_velocity = (0.3, -0.2, 0.1))
    run = started(
        UNIT,
        together(UNIT, spread(2));
        options...,
        cross_section = 0,
        E_iz = 1,
        neutral_thermal_energy = 1.5,
        neutral_exhaust = 1500,
        neutral_feed = feed,
    )
    foreach(_ -> step!(run..., 1 / 100), 1:80)
    d = electrostatic_diagnostics(run...).neutral_bath
    @test 0 < d.remaining.thermal_energy < d.remaining.energy / big(2)^280
    @test all(q -> ispow2(denominator(q)), row(d.exhaust.total))
    # A cold gas moves with one velocity, so the exhaust rounds nothing but the mass.
    cold = gas(1, (1 // 3, -2 // 7, 0), 0; m = 5)
    stock = H._ionizing_es_maxwell_realizable(cold[1], Tuple(cold[2:4]), cold[5])
    (; removed) = H._ionizing_es_maxwell_split(Q(1), Q(0), Q(1 // 2), stock)
    @test ispow2(denominator(removed.mass)) && removed.momentum[1] == removed.mass / 3
end

@testset "The split of a gas is exact, and both parts stay physical" begin
    third = (1 // 3, -2 // 7, 0)
    for heat_part in (Q(1 // 9), Q(0), 1 // big(2)^400)
        whole = gas(1, third, heat_part; m = 5)
        stock = H._ionizing_es_maxwell_realizable(whole[1], Tuple(whole[2:4]), whole[5])
        (; removed, remaining) = H._ionizing_es_maxwell_split(Q(1), Q(0), Q(1 // 2), stock)
        parts = row(removed), row(remaining)
        @test sum(parts) == whole && near(parts[1], whole ./ 3)
        @test all(part -> (heat(part) > 0) == (heat_part > 0) && heat(part) >= 0, parts)
    end
    for value in (Q(1 // 3), Q(-1 // 3), Q(7), Q(0), big(2)^300 // 3, 1 - 1 // big(2)^129)
        rounded = H._ionizing_es_round_down(value)
        odd = numerator(rounded) >> trailing_zeros(numerator(rounded) + iszero(rounded))
        @test ispow2(denominator(rounded)) && ndigits(odd; base = 2) <= 128
        @test sign(rounded) == sign(value) && 0 <= abs(value) - abs(rounded)
        @test abs(value - rounded) <= abs(value) / big(2)^127
    end
end

@testset "A gas gives no more than it has" begin
    options = (; cross_section = CERTAIN, E_iz = 0)
    start(inventory, thermal; more...) = started(
        UNIT,
        together(UNIT, spread(1));
        options...,
        neutral_inventory = inventory,
        neutral_thermal_energy = thermal,
        more...,
    )
    # The last atom never carries exactly the remaining momentum and energy.
    run = start(1, 1)
    check_rejected(() -> step!(run..., 1 / 16), "leaves unbalanced momentum or energy", run...)
    # The feed of the first step does not suffice for one event.
    feed = (rate = 2, velocity = (0, 0, 0), thermal_energy_per_neutral = 1 / 4)
    run = start(0, 0; neutral_feed = feed)
    check_rejected(() -> step!(run..., 1 / 8), "exceeds the remaining neutral inventory", run...)
    # At unit thermal energy the sampled speed scales as 2^-450. Taking one atom out of
    # 2^900 gives the bath a nonzero drift of order 2^-1350, below the range of Float64.
    run = start(2.0^900, 1)
    check_rejected(() -> step!(run..., 1 / 8), "bulk velocity must remain represented", run...)
    @test electrostatic_diagnostics(run...).neutral_bath.remaining.weight == 2.0^900
    # In a smaller bath only the damaged target gives a drift below the stored range.
    run = start(2.0^300, 1)
    step!(run..., 1 / 8)
    tiny = put(nextfloat(0.0), :birth_target_velocities, 1, 2)
    check_damage(run, "bulk velocity must remain represented" => tiny)
    run = start(4, 0)
    step!(run..., 1 / 16)
    @test electrostatic_diagnostics(run...).neutral_bath.remaining.weight == 3
end

bath(inventory, velocity, thermal_energy) = (; inventory, velocity, thermal_energy)
const BATHS = [
    bath(12, (0.5, 0.25, 0), 9) bath(6, (0, -0.5, 0.25), 0)
    bath(0, (0, 0, 0), 0) bath(9, (-0.25, 0, 0), 4)
    bath(8, (0, 0, 0), 2) bath(10, (0.125, 0.25, 0), 20)
]

@testset "Drift brings a thermal draw back into range, $T" for T in (Float32, Float64)
    # With neutral mass 1/512 and energy 3v/4 the thermal speed is v.
    # The first draw is about 2.349. Only the product exceeds floatmax.
    g = FourierGrid((4,), (one(T),))
    v, inventory = ldexp(one(T), exponent(floatmax(T))), 128floatmin(T)
    energy = T(0.75) * v
    rng = Xoshiro(121)
    draws = ntuple(_ -> randn(rng, T), 3)
    wind = (-v, zero(T), zero(T))
    target = T.(Q.(wind) .+ Q(v) .* Q.(draws))
    @test !isfinite(v * draws[1]) && all(isfinite, target)
    for cells in (false, true)
        function fresh(drift)
            species = together(g, [(1 / 8,)]; speed = 0, weight = inventory / 64)
            foreach(ps -> ps.m = T(1 / 1024), species)
            options = if cells
                (; neutral_cell_baths = fill(bath(inventory, drift, energy), 4))
            else
                (;
                    neutral_inventory = inventory,
                    neutral_velocity = drift,
                    neutral_thermal_energy = energy,
                )
            end
            return started(g, species; cross_section = 8, E_iz = 0, rng = Xoshiro(121), options...)
        end
        run = fresh(wind)
        before = deepcopy(run[2])
        dt = T(1 / 8)
        step!(run..., dt)
        check_batch(run..., before, [(1, target)], dt)
        restored = fresh(wind)
        H._restore_checkpoint_state!(restored..., H._checkpoint_state(run...))
        @test isempty(differences(saved_state(restored...), saved_state(run...)))

        # Without the opposing wind the final draw really does exceed the range.
        failed = fresh((v, zero(T), zero(T)))
        check_rejected(() -> step!(failed..., dt), "targets must be finite", failed...)
    end
end

@testset "A drifting gas can leave a slow thermal target, $T" for T in (Float32, Float64)
    # Each separately rounded thermal contribution exactly cancels the drift.
    # With one rounding, a stationary electron is above threshold while a
    # primary moving with the target cannot react. The field has no active mode.
    g = FourierGrid((2,), (one(T),))
    rng = Xoshiro(1)
    draws = ntuple(_ -> randn(rng, T), 3)
    speed = T(1.5)
    drift = map(z -> -(speed * z), draws)
    target = T.(Q.(drift) .+ Q(speed) .* Q.(draws))
    squared = sum(abs2, Q.(target))
    loss = T(squared / 4)
    @test 0 < loss < squared / 2
    area = T(128 / sqrt(Float64(squared)))
    @test 64 * area * sqrt(Float64(squared)) > 40
    # The mass is 4 per atom and 256 in total, so 3 M v_t²/2 = 864.
    for cells in (false, true), hit in (true, false)
        function fresh()
            species = together(g, [(1 / 4,)]; speed = 0)
            species[2].m = T(3)
            hit || foreach(c -> species[1].v[c][1] = target[c], 1:3)
            options = if cells
                (; neutral_cell_baths = fill(bath(64, drift, 864), 2))
            else
                (; neutral_inventory = 64, neutral_velocity = drift, neutral_thermal_energy = 864)
            end
            return started(
                g,
                species;
                cross_section = area,
                E_iz = loss,
                rng = Xoshiro(1),
                options...,
            )
        end
        run = fresh()
        original = deepcopy(run[2])
        policy = H._checkpoint_state(run...).source_policy
        step!(run..., one(T))
        expected = copy(rng)
        hit && rand(expected, T)
        @test run[1].rng == expected
        @test run[1].nextid == (hit ? 5 : 3)
        events = hit ? [(1, target)] : Tuple{Int,NTuple{3,T}}[]
        check_batch(run..., original, events, one(T))
        saved = H._checkpoint_state(run...)
        @test saved.source_policy != policy
        restored = fresh()
        @test_throws ArgumentError H._restore_checkpoint_state!(
            restored...,
            merge(saved, (source_policy = policy,)),
        )
        H._restore_checkpoint_state!(restored..., saved)
        for dt in (zero(T), T(1 / 8))
            step!(run..., dt)
            step!(restored..., dt)
            @test isempty(differences(saved_state(restored...), saved_state(run...)))
        end
    end
end

@testset "Electrons ionize the gas of their cell" begin
    dt, E_iz, species = 1 / 32, 1 / 16, plasma(PLANE, 40)
    before = moved(PLANE, species, dt)
    cells = [gas(b.inventory, b.velocity, b.thermal_energy) for b in vec(BATHS)]
    run = started(PLANE, species; cross_section = 2, E_iz, neutral_cell_baths = BATHS)
    cell(p) = 1 + sum(floor.(Int, (before[1].x[1][p] / 0.5, before[1].x[2][p] / 0.4)) .* (1, 3))
    # A cell has the area 0.2.
    of_cell(p) = (vec(BATHS)[cell(p)].inventory / 0.2, cells[cell(p)])
    events = drawn(Xoshiro(3), before[1], dt, e -> 2, E_iz, of_cell)
    step!(run..., dt)
    @test 5 <= length(events) <= 35
    r = check_batch(run..., before, events, dt)
    d = electrostatic_diagnostics(run...).neutral_cell_baths
    used = [total(debit(before[1], e) for e in events if cell(e[1]) == j) for j = 1:6]
    @test map(row, d.last.per_cell) == map(row, d.total.per_cell) == used
    @test map(row, d.remaining) == cells .- used
    @test row(d.last.debit) == sum(used)
    @test d.last.primary_lab_loss == kinetic(before[1]) - kinetic(species[1], 1:40)
    @test d.last.primary_lab_loss == r.kinetic_loss + d.last.bath_work
    @test (d.cell_shape, d.cell_volume) == ((3, 2), Q(1.5) * Q(0.8) / 6)
    @test isnothing(d.remaining[2].bulk_velocity) && isnothing(d.remaining[2].thermal_speed)
    @test d.remaining[1].bulk_velocity == drift(cells[1] .- used[1])
    @test d.remaining[1].thermal_speed == thermal_speed(cells[1] .- used[1])
    @test d.remaining[1].thermal_energy == heat(cells[1] .- used[1])
    @test d.remaining[1].weight == d.remaining[1].mass / Q(7 // 2)
end

"Move packets of each cell: most gas moves with the drift, the rest faster or slower on each axis."
function streamed(g, cells, dt)
    D = length(g.n)
    result = [zeros(Q, g.n) for _ = 1:5]
    for (j, whole) in enumerate(cells)
        iszero(whole[1]) && continue
        v = Q(thermal_speed(whole))
        shifts = [[Q(0), Q(0), Q(0)]]
        iszero(v) || append!(shifts, [s .* 2v .* ((1:3) .== d) for d = 1:D for s in (-1, 1)])
        for (k, shift) in enumerate(shifts)
            part = k > 1 ? Q(1 // 8) : 1 - Q(length(shifts) - 1) / 8
            # The packets move apart with some of the internal energy.
            apart = (length(shifts) - 1) * whole[1] * (2v)^2 / 16
            energy = whole[5] - apart + sum(shift .* whole[2:4]) + whole[1] * sum(abs2, shift) / 2
            packet = part .* [whole[1]; whole[2:4] .+ whole[1] .* shift; energy]
            speed = Q.(drift(whole)) .+ shift
            place = zeros(Q, g.n)
            place[j] = 1
            overlap = shifted(place, Q(dt) .* speed[1:D] .* g.n ./ Q.(g.L))
            foreach((a, b) -> a .+= b .* overlap, result, packet)
        end
    end
    return [[a[j] for a in result] for j in eachindex(cells)]
end

@testset "The gas of a cell spreads by drift and heat, $name" for (name, g, baths) in (
    ("warm", PLANE, BATHS),
    ("cold", UNIT, [bath(w, (0.3, -0.2, 0.1), 0) for w in (1, 2, 0.5, 3)]),
    ("two cold winds", UNIT, [bath(w, (0.5w, 0, 0), 0) for w in (1, 2, 1, 2)]),
)
    run = started(
        g,
        together(g, [0.1 .* g.L, 0.7 .* g.L]);
        cross_section = 0,
        E_iz = 1,
        neutral_cell_baths = baths,
        neutral_cell_bath_transport = :ballistic_moments,
    )
    cells = [gas(b.inventory, b.velocity, b.thermal_energy; m = 5) for b in vec(baths)]
    for dt in STEPS
        step!(run..., dt)
        d = electrostatic_diagnostics(run...).neutral_cell_baths
        after, expected = map(row, d.remaining), streamed(g, cells, dt)
        scale = maximum(maximum.(abs, cells))
        @test maximum(maximum.(abs, after .- expected)) <= 1e-13 * scale
        @test sum(after) == sum(cells)
        @test row(d.transport.before) == row(d.transport.after) == sum(cells)
        @test map(row, d.transport.per_cell) == after .- cells
        @test d.transport.thermal_change == sum(heat, after) - sum(heat, cells)
        name == "cold" && @test all(iszero ∘ heat, after)
        cells = after
    end
    # Different winds mix in a cell and warm it, so only the later steps round all cells.
    foreach(_ -> step!(run..., 1 / 100), 1:12)
    d = electrostatic_diagnostics(run...).neutral_cell_baths
    @test maximum(cell -> maximum(bits, row(cell)), d.remaining) <= 800
end

@testset "A drift cannot overwrite neutral feed knots" begin
    # The positions equal the knot times, so a value check alone admits the alias.
    species = together(UNIT, map(t -> (t - 1 / 128,), PULSE.times))
    feed = (rate = PULSE, velocity = (0, 0, 0), thermal_energy_per_neutral = 1)
    run = started(
        UNIT,
        species;
        cross_section = 0,
        E_iz = 1,
        neutral_inventory = 1,
        neutral_thermal_energy = 1,
        neutral_feed = feed,
    )
    st = step!(run..., 1 / 128)
    times = st.thermal_bath.feed.rate.times
    @test species[1].x[1] == times
    before = saved_state(run...)
    for ps in (species[1], st.inner.collection.staged[1])
        original = ps.x
        ps.x = (times,)
        @test_throws "neutral schedules must not share" step!(run..., 7 / 128)
        ps.x = original
        @test isempty(differences(saved_state(run...), before))
    end
    step!(run..., 7 / 128)
    @test electrostatic_diagnostics(run...).neutral_bath.remaining.weight == 1 + 3 // 64
end

@testset "An earlier exhaust must fit the elapsed exposure" begin
    delayed = (times = (1, 2), rates = (1, 1))
    function run_before_last(steps, exhaust = delayed)
        species = together(UNIT, [(1 / 4,)]; speed = 0)
        species[1].v[2][1] = 1
        run = started(
            UNIT,
            species;
            rng = Xoshiro(12),
            neutral_inventory = 8,
            neutral_thermal_energy = 0,
            neutral_exhaust = exhaust,
            cross_section = 1,
            E_iz = 1 / 8,
        )
        foreach(_ -> step!(run..., 1 / 64), 1:steps)
        return run
    end
    # Two small steps miss. At the next step the draw 0.550 lies
    # between 1-exp(-1/2) for four atoms and 1-exp(-1) for eight.
    fresh() = run_before_last(1)
    advance(st, ps) = step!(st, ps, st.step == 1 ? 1 / 64 : 1 / 8)
    half = put(Q(20), :bath_total_exhaust, :mass)
    first = "first Maxwellian exhaust differs"
    check_restart(fresh, advance; refused = [first => half])
    history = run_before_last(2)
    check_damage(history, first => half)
    advance(history...)
    d = electrostatic_diagnostics(history...)
    @test (d.last_ionization.events, d.neutral_remaining, d.nextid) == (1, 7, 5)

    # With three or more steps the earlier individual intervals are
    # unknown. No drain can precede a pulse or vanish after it.
    prior = "earlier Maxwellian exhaust disagrees"
    check_damage(run_before_last(3), prior => half)
    pulse = (times = (0, 1 / 64), rates = (64, 64))
    drained = run_before_last(3, pulse)
    @test electrostatic_diagnostics(drained...).neutral_remaining == 4
    check_damage(drained, prior => put(Q(0), :bath_total_exhaust, :mass))
end

@testset "An earlier drain preserves common drift and cannot empty a warm bath" begin
    pulse = (times = (0, 1 / 4), rates = (4, 4))
    run = started(
        UNIT,
        together(UNIT, [(1 / 8,)]; speed = 0);
        neutral_inventory = 8,
        neutral_thermal_energy = 4,
        neutral_velocity = (0.0, 0.25, 0.0),
        neutral_exhaust = pulse,
        cross_section = 0,
        E_iz = 0,
    )
    foreach(_ -> step!(run..., 1 / 8), 1:3)
    # The pulse has ended. The claimed 3/4 exceeds 1-exp(-1).
    function excess(r)
        return merge(r, (mass = Q(30), momentum = (Q(0), Q(15 // 2), Q(0))))
    end
    check_damage(
        run,
        "integrated exposure" => put(excess, :bath_total_exhaust),
        "changed a common velocity" => put(Q(1), :bath_total_exhaust, :momentum, 1),
    )
end

@testset "An earlier drain must remove heat with the mass" begin
    pulse = (times = (0, 1 / 4), rates = (4, 4))
    for T in (Float32, Float64), supplied in (false, true), speed in (0, 2^24)
        g = FourierGrid((4,), (one(T),))
        wind = (zero(T), T(speed), zero(T))
        feed = (rate = 32, velocity = wind, thermal_energy_per_neutral = 1 / 2)
        run = started(
            g,
            together(g, [(1 / 8,)]; speed = 0);
            neutral_inventory = supplied ? 0 : 8,
            neutral_thermal_energy = supplied ? 0 : 4,
            neutral_velocity = wind,
            neutral_feed = supplied ? feed : nothing,
            neutral_exhaust = pulse,
            cross_section = 0,
            E_iz = 0,
        )
        foreach(_ -> step!(run..., 1 / 4), 1:3)
        # Half of the first interval's 40 mass and 4 heat leaves.
        # The next two intervals are quiet. Each edited energy still
        # gives physical moments for both the removed and retained gas.
        record = H._checkpoint_state(run...)
        drained = record.bath_total_exhaust
        @test drained.mass == 20
        @test drained.energy - sum(abs2, drained.momentum) / (2 * drained.mass) == 2
        H._restore_checkpoint_state!(run..., record)
        edit(amount) = put(x -> x + amount, :bath_total_exhaust, :energy)
        message = "earlier Maxwellian exhaust energy"
        check_damage(run, message => edit(-2), message => edit(1 // big(2)^110))
    end
end

@testset "A run with a gas continues from a file" begin
    law, wind = table((0, 1), (1 / 8, 1 / 8)), (-0.25, 0.125, 0.0)
    settings = (; neutral_inventory = 64, neutral_velocity = wind, neutral_thermal_energy = 30)
    function source(cross_section; g = UNIT, options...)
        places = length(g.n) == 1 ? spread(16) : [mod.(k .* (0.3, 0.17), g.L) for k = 1:16]
        all_options = (; cross_section, E_iz = 1 / 8, options...)
        return () -> started(g, together(g, places); deepcopy(all_options)...)
    end
    feed(rate) =
        (; neutral_feed = (; rate, velocity = (0.5, 0, 0), thermal_energy_per_neutral = 1 / 4))
    drain = (; neutral_exhaust = PULSE)
    # The feed begins later and the final addition rounds away the first
    # step. Its receipt alone cannot distinguish an unresolved opening.
    late = source(0; settings..., feed(PULSE)...)()
    step!(late..., 2floatmin(Float64))
    step!(late..., 1 / 8)
    @test H._checkpoint_state(late...).bath_previous_time == 2floatmin(Float64)
    check_damage(late, "bath clock differs" => put(nextfloat(0.0), :bath_previous_time))
    scheduled = source(0; settings..., feed(PULSE)..., drain...)()
    reservoir = first(scheduled).thermal_bath
    check_schedule_damage(
        scheduled,
        () -> step!(scheduled..., 1 / 16),
        () -> electrostatic_diagnostics(scheduled...),
        SCHEDULE_ERROR => (reservoir.feed.rate.prefix, 2, 11),
        SCHEDULE_ERROR => (reservoir.exhaust.prefix, 2, 17);
        idle = () -> step!(scheduled..., 0),
    )
    scatter = (; elastic_neutral = (nσ = 0.5, mass = 4, velocity = (0, 0, 0), rng = Xoshiro(8)))
    check_sources(
        19 => source(1 / 8; settings...),
        20 => source(law; settings...),
        21 => source(1 / 8; settings..., feed(32)...),
        24 => source(law; settings..., feed(PULSE)...),
        35 => source(1 / 8; settings..., drain...),
        38 => source(law; settings..., feed(32)..., neutral_exhaust = 2),
        4 => source(1 / 8; settings..., scatter...),
    )
    run = source(law; settings..., feed(32)..., neutral_exhaust = 2)()
    foreach(_ -> step!(run..., 1 / 16), 1:2)
    electrons = first(run[2])
    ionizer = findfirst(==(H._checkpoint_state(run...).bath_witnesses[1].primary_id), electrons.id)
    changed(name) = put(nextfloat, :inner, :species, 1, name, 1, ionizer)
    check_damage(
        run,
        "neutral feed configuration differs" => put(nothing, :neutral_feed),
        "neutral exhaust configuration differs" => put(nothing, :neutral_exhaust),
        "primary and birth pair differ in weight or position" => changed(:x),
        "primary velocity differs from replay" => changed(:v),
        "latest receipts differ from replay" => put(raise, :last_bath_work),
        "invalid Maxwellian ionization target-frame work" => put(0, :bath_work),
    )
    neutral_cell_baths =
        [bath(16, wind, 6), bath(9, (0, 0, 0), 0), bath(8, wind, 2), bath(20, wind, 0)]
    baths = (; neutral_cell_baths)
    flow = (; neutral_cell_bath_transport = :ballistic_moments)
    check_sources(
        53 => source(1 / 8; baths...),
        54 => source(law; baths...),
        57 => source(1 / 8; baths..., flow...),
    )
    plane = (; g = PLANE, neutral_cell_baths = BATHS)
    check_sources(55 => source(1 / 4; plane...), 60 => source(law; plane..., flow...))
end

@testset "Invalid gases are refused" begin
    species = together(UNIT, spread(2))
    base = (; cross_section = 1, E_iz = 1)
    warm = (; base..., neutral_inventory = 4, neutral_thermal_energy = 1)
    start(; options...) = ionizing(UNIT, species; warm..., options...)
    feed = (rate = 1, velocity = (0, 0, 0), thermal_energy_per_neutral = 1)
    inlet(neutral_thermal_energy = 1; options...) =
        start(; neutral_thermal_energy, neutral_feed = (; feed..., options...))
    good = fill(bath(1, (0, 0, 0), 1), 4)
    cells(neutral_cell_baths; options...) =
        ionizing(UNIT, species; base..., neutral_cell_baths, options...)
    one_cell(b) = cells([good[1:3]; [b]])
    streams = ((fraction = 1, velocity = (1, 0, 0)),)
    check_inputs(
        "neutral_thermal_energy must be finite" => () -> start(; neutral_thermal_energy = -1),
        "must be a finite nonnegative real" => () -> start(; neutral_thermal_energy = "1"),
        "must survive grid conversion" => () -> start(; neutral_thermal_energy = big"1e-400"),
        "requires its own reaction source" => () -> start(; neutral_streams = streams),
        "thermal speed must remain represented" =>
            () -> start(; neutral_inventory = 1e-320, neutral_thermal_energy = 1e300),
        "an empty Maxwellian bath requires" => () -> start(; neutral_inventory = 0),
        "neutral_feed requires a Maxwellian" => () -> inlet(nothing),
        "neutral_exhaust requires a Maxwellian" =>
            () -> start(; neutral_thermal_energy = nothing, neutral_exhaust = 1),
        "neutral_feed requires rate, velocity" => () -> start(; neutral_feed = (; rate = 1)),
        "rate must be positive" => () -> inlet(; rate = 0),
        "schedule requires times and rates" => () -> inlet(; rate = (; times = (0, 1))),
        "nonnegative rates and a positive knot" =>
            () -> inlet(; rate = (times = (0, 1), rates = (0, 0))),
        "thermal_energy_per_neutral must be finite" =>
            () -> inlet(; thermal_energy_per_neutral = -1),
        "requires neutral_cell_baths" =>
            () -> start(; neutral_cell_bath_transport = :ballistic_moments),
        "must be :ballistic_moments" => () -> cells(good; neutral_cell_bath_transport = :fluid),
        "one entry per periodic grid cell" => () -> cells(good[1:3]),
        "needs inventory, velocity and thermal_energy" => () -> one_cell((; inventory = 1)),
        "bath inventory must be finite" => () -> one_cell(bath(-1, (0, 0, 0), 1)),
        "bath thermal_energy must be finite" => () -> one_cell(bath(1, (0, 0, 0), Inf)),
        "a cell-resolved neutral reservoir requires" => () -> cells(good; neutral_inventory = 1),
    )
end

@testset "An empty transported cell restarts before and after another drift" begin
    function fresh()
        return started(
            UNIT,
            together(UNIT, [(1 / 8,)]; speed = 0);
            neutral_cell_baths = [bath(w, (0, 0, 0), 0) for w in (4, 0, 0, 8)],
            neutral_cell_bath_transport = :ballistic_moments,
            cross_section = 0,
            E_iz = 1 / 8,
        )
    end
    # After one drift there are empty closing cells. After two the
    # opening cells and the closing cells both contain shared zeros.
    for count = 1:2
        advance(st, ps) = foreach(_ -> step!(st, ps, 1 / 64), 1:count)
        check_restart(fresh, advance)
    end
end

@testset "Cold gas at rest cannot exchange cells between drifts" begin
    species = together(UNIT, [(1 / 8,)]; speed = 0)
    species[1].v[2][1] = 1
    run = started(
        UNIT,
        species;
        neutral_cell_baths = [bath(w, (0, 0, 0), 0) for w in (4, 4, 4, 8)],
        neutral_cell_bath_transport = :ballistic_moments,
        cross_section = 1 / 4,
        E_iz = 1 / 8,
        rng = Xoshiro(12),
    )
    foreach(_ -> step!(run..., 1 / 64), 1:2)
    @test iszero(first(run).total.events)
    # Swapping the opening and the closing masses passes conservation
    # and replay of the last draw. It would change the next draw's result.
    swap = put(reverse, :cell_bath_transport_opening) ∘ put(reverse, :cell_bath_remaining)
    check_damage(run, "stationary cell Maxwellian inventory" => swap)
    step!(run..., 1 / 8)
    @test (first(run).last.events, first(run).nextid) == (0, 3)
    check_damage(run, "stationary cell Maxwellian inventory" => swap)
end
