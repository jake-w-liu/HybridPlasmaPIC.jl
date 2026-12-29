# Neutral matter at rest or in motion in the cells of the grid. Particles that react take it from
# their cell, and it moves, grows and drains between the reactions.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
include("support/ionizing.jl")
include("../support/schedule_damage.jl")
include("../models/support/saved_states.jl")
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const DRIFTS = ((-0.5, 0.0, 0.0), (0.25, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.0))
cell(inventory, velocity) = (; inventory, velocity)
stock(inventories, velocities = DRIFTS) = collect(map(cell, inventories, velocities))
diagnostics(run) = electrostatic_diagnostics(run...).neutral_cell_stock

@testset "Each electron reacts with the cell that it occupies" begin
    # After moving by 1/8 the electrons sit on the seam, on the face at 1/4 and inside the third
    # cell. A face belongs to the cell above it.
    options = (; cross_section = CERTAIN, E_iz = 1 / 8)
    places = [(7 / 8,), (1 / 8,), (1 / 2,)]
    run = started(UNIT, together(UNIT, places); options..., neutral_cells = stock((2, 3, 4, 0)))
    step!(run..., 1 / 8)
    electrons, ions = run[2]
    @test electrons.x[1] == [0, 1 / 4, 5 / 8, 0, 1 / 4, 5 / 8]
    for j = 1:3
        drift = collect(DRIFTS[j])
        @test velocity(electrons, j + 3) == velocity(ions, j + 3) == drift
        relative = [1, 0, 0] .- drift
        kept = sqrt(1 - 1 / 4 / sum(abs2, relative))
        @test Float64.(velocity(electrons, j)) ≈ drift .+ kept .* relative rtol = 8eps()
    end
    d = diagnostics(run)
    @test (d.remaining_weight, d.cell_volume) == ([1, 2, 3, 0], 1 // 4)
    @test d.last.debited_weight == [1, 1, 1, 0] && d.total == d.last
    debit = d.last.neutral_debit
    @test (debit.mass, debit.momentum) == (15, (-5 // 4, 5 // 2, 0))
    work = sum(j -> sum(Q.(DRIFTS[j]) .* ([1, 0, 0] .- velocity(electrons, j))), 1:3)
    @test d.last.bath_work == work
    @test d.last.primary_lab_loss == 3 // 2 - kinetic(electrons, 1:3)

    # One short cell stops the step, although the others hold enough.
    run = started(UNIT, together(UNIT, places); options..., neutral_cells = stock((2, 0.5, 4, 0)))
    check_rejected(() -> step!(run..., 1 / 8), "remaining cold cell stock", run...)
end

@testset "Cells of a plane are numbered along the first axis" begin
    cells = [cell(10i + j, (i / 8, j / 8, 0)) for i = 1:3, j = 1:2]
    places = [(1.3, 0.1), (0.1, 0.5)]
    for neutral_cells in (cells, vec(cells), Tuple(cells))
        options = (; cross_section = CERTAIN, E_iz = 0, neutral_cells)
        run = started(PLANE, together(PLANE, places); options...)
        step!(run..., 1 / 8)
        ions = run[2][2]
        @test velocity(ions, 3) == [3, 1, 0] .// 8 && velocity(ions, 4) == [1, 2, 0] .// 8
        d = diagnostics(run)
        @test d.remaining_weight == [11, 21, 30, 11, 22, 32]
        @test (d.cell_shape, d.last.debited_weight) == ((3, 2), [0, 0, 1, 1, 0, 0])
    end
end

@testset "Neutral matter moves, grows and drains, $name" for (name, g, speed, options) in (
    ("all together", PLANE, (1.7, -0.9, 0.3), (:transport, :supply, :exhaust)),
    ("whole cells", UNIT, (-4.0, 0.0, 0.0), (:transport,)),
    ("parts of cells", UNIT, (3.0, 0.0, 0.0), (:transport,)),
    ("supply", UNIT, (0.0, 0.5, 0.0), (:supply,)),
    ("exhaust", UNIT, (0.0, 0.5, 0.0), (:transport, :exhaust)),
)
    n = prod(g.n)
    initial = Q.(1:n) ./ 2
    supply = [1 / 4, nothing, PULSE, 0, 2, 1][1:n]
    exhaust = [PULSE, 1 / 2, nothing, 8, PULSE, 0][1:n]
    settings = (;
        neutral_cell_transport = :transport in options ? :ballistic_periodic : nothing,
        neutral_cell_supply = :supply in options ? supply : nothing,
        neutral_cell_exhaust = :exhaust in options ? Tuple(exhaust) : nothing,
    )
    cells = stock((1:n) ./ 2, fill(speed, n))
    species = together(g, [0.1 .* g.L, 0.7 .* g.L])
    run = started(g, species; cross_section = 0, E_iz = 1, neutral_cells = cells, settings...)
    near(a, b) = all(abs.(a .- vec(b)) .<= vec(b) ./ big(2)^120)
    weights, added, removed = reshape(initial, g.n), zeros(Q, n), zeros(Q, n)
    for (k, dt) in enumerate(STEPS)
        step!(run..., dt)
        d = diagnostics(run)
        if hasproperty(d, :transport)
            shift = Q(dt) .* Q.(speed[1:length(g.n)]) .* g.n ./ Q.(g.L)
            @test near(d.transport.before_weight, weights)
            weights = shifted(weights, shift)
            @test near(d.transport.after_weight, weights)
            @test (d.transport.velocity, d.transport.cell_displacement) == (speed, shift)
            @test d.transport.before == d.transport.after
        end
        if hasproperty(d, :supply)
            gain = amount.(supply, k)
            added += gain
            weights += reshape(gain, g.n)
            @test d.supply.last.added_weight == gain && d.supply.total.added_weight == added
            @test d.supply.total.added.mass == 5 * sum(added)
        end
        if hasproperty(d, :exhaust)
            x = reshape(amount.(exhaust, k), g.n)
            loss = weights .* x ./ (1 .+ x)
            removed += vec(loss)
            weights -= loss
            @test near(d.exhaust.last.removed_weight, loss)
            @test near(d.exhaust.total.removed_weight, removed)
            @test sum(d.exhaust.total.removed_weight) * 5 == d.exhaust.total.removed.mass
            balance = sum(d.exhaust.total.removed_weight) + sum(d.remaining_weight)
            @test balance == sum(initial) + sum(added)
        end
        @test near(d.remaining_weight, weights)
        name in ("whole cells", "supply") && @test d.remaining_weight == vec(weights)
        @test electrostatic_diagnostics(run...).neutral_remaining == sum(d.remaining_weight)
    end
    # The stored fractions stay short. Exact ones would gain a hundred digits in every step.
    foreach(_ -> step!(run..., 1 / 100), 1:12)
    @test maximum(bits, diagnostics(run).remaining_weight) <= 400
end

@testset "Exact stock rounding and totals on a shared drift" begin
    # Around one the 128th significant bit is 2^-127. Exercise either
    # sign, both sides of the rounding boundary, and an odd denominator.
    quantum = Q(1, big(1) << 127)
    for sign in (-1, 1), remainder in (Q(0), Q(1, 2), Q(2, 3))
        amount = sign * (1 + (1 + remainder) * quantum)
        @test H._ionizing_es_round_down(amount) == sign * (1 + quantum)
    end
    weights = Q[1, 1//8, 0, quantum]
    for first_weight in (Q(1), Q(1, 7))
        weights[1] = first_weight
        original = deepcopy(weights)
        @test H._ionizing_es_sum_weights(weights) == sum(weights)
        @test weights == original
    end
end

@testset "Supply comes before the reactions and exhaust after them" begin
    options = (; cross_section = CERTAIN, E_iz = 0, neutral_cells = stock((0, 0, 3, 1)))
    rates = (; neutral_cell_supply = (0, 16, 0, 0), neutral_cell_exhaust = (8, 8, 8, 0))
    run = started(UNIT, together(UNIT, [(1 / 4,), (1 / 2,)]); options..., rates...)
    step!(run..., 1 / 8)
    # The second cell receives two, gives one and loses half of the rest, like the third.
    @test diagnostics(run).remaining_weight == [0, 1 // 2, 1, 1]
end

@testset "A first half-cell shift and an exact exhaust receipt" begin
    # Shifting [2,0,2,0] or its reverse by half a cell gives the same stock.
    # Only the configured initial distribution identifies the correct opening.
    run = started(
        UNIT,
        together(UNIT, spread(1));
        neutral_cells = stock([2, 0, 2, 0], fill((1, 0, 0), 4)),
        neutral_cell_transport = :ballistic_periodic,
        neutral_cell_exhaust = fill(1, 4),
        cross_section = 0,
        E_iz = 0,
    )
    step!(run..., 1 / 8)
    d = diagnostics(run)
    @test d.transport.after_weight == ones(4)
    # Exposure 1/8 removes 1/9. Its leading bit is 2^-4, so bit 128
    # is 2^-131 and must be kept even when the truncated numerator is odd.
    scale = big(2)^131
    removed = div(scale, 9) // scale
    @test d.exhaust.last.removed_weight == fill(removed, 4)
    @test d.remaining_weight == fill(1 - removed, 4)
    check_damage(
        run,
        "initial pre-translation stock differs" => put(reverse, :cell_transport_opening),
        "initial counts must be nonnegative" => put(-1, :initial_counts, 1),
        "initial counts must be nonnegative" => put(-1, :initial_counts, 2),
    )
end

@testset "A cell cannot spend the same inventory in two batches" begin
    # The same primary steps from cell 2 to cell 3. The newborns stay at rest.
    run = started(
        UNIT,
        together(UNIT, [(1 / 8,)]);
        neutral_cells = stock([0, 1, 1.5, 0], fill((0, 0, 0), 4)),
        cross_section = CERTAIN,
        E_iz = 0,
    )
    step!(run..., 1 / 4)
    step!(run..., 1 / 4)
    @test H._checkpoint_state(run...).birth_targets == [2, 3]
    # Assigning the earlier birth to cell 3 preserves the global budget
    # but leaves only half a neutral for the final unit-weight birth.
    check_damage(run, "remaining target stream inventory" => put(3, :birth_targets, 1))
    # The oldest pair has already moved past its birth step. Its electron
    # cannot reuse a seed ID, even if the latest batch still replays.
    ids = run[2][1].id
    first_birth = ids[2]
    ids[2] = ids[1]
    @test_throws "birth pairs lost ids" diagnostics(run)
    @test_throws "birth pairs lost ids" step!(run..., 0)
    ids[2] = first_birth
    @test diagnostics(run).remaining_weight == [0, 0, 1 // 2, 0]
end

@testset "A run with neutral cells continues from a file" begin
    law = table((0, 1), (1 / 32, 1 / 32))
    function source(g, cross_section; velocities = DRIFTS, options...)
        n = prod(g.n)
        neutral_cells = stock(fill(64, n), [velocities[mod1(k, end)] for k = 1:n])
        places = [mod.(k .* (0.3, 0.17), g.L) for k = 1:12]
        species = together(g, length(g.n) == 1 ? spread(16) : places)
        settings = (; cross_section, E_iz = 1 / 8, neutral_cells, options...)
        return () -> started(g, deepcopy(species); settings...)
    end
    drain = (; neutral_cell_exhaust = fill(1 / 2, 4))
    feed = (; neutral_cell_supply = fill(PULSE, 4))
    # A constant drain sees the difference of the two exact times. Shifting
    # both by a subnormal quantum leaves every withdrawal unchanged.
    function shift_times(ticks)
        shift = ticks * Q(nextfloat(0.0))
        return put(
            p -> (; p..., opening_elapsed = p.opening_elapsed + shift, elapsed = p.elapsed + shift),
            :cell_exhaust_phase,
        )
    end
    plain = source(UNIT, 0; drain...)()
    foreach(_ -> step!(plain..., 1 / 8), 1:2)
    message = "cold cell reservoir clock differs"
    check_damage(plain, message => shift_times(2))
    step!(plain..., 1 / 8)
    # Even two ticks, which lie on the duration lattice, cannot be the
    # remainder of two resolved intervals whose public sum is 1/4.
    check_damage(plain, message => shift_times(1), message => shift_times(2))
    step!(plain..., 1 / 8)
    check_damage(plain, message => shift_times(1))
    for T in (Float32, Float64)
        tiny = 2floatmin(T)
        for (a, b) in ((tiny, tiny), (tiny, floatmax(T)), (eps(T) / 2, one(T)))
            @test H._ionizing_es_cell_elapsed_matches(Q(a) + Q(b), a + b, 2)
        end
    end
    run = source(UNIT, 0; feed..., neutral_cell_exhaust = fill(PULSE, 4))()
    reservoir = first(run).neutral_streams.reservoir
    check_schedule_damage(
        run,
        () -> step!(run..., 1 / 16),
        () -> electrostatic_diagnostics(run...),
        SCHEDULE_ERROR => (reservoir.supply[1].prefix, 2, 11),
        SCHEDULE_ERROR => (reservoir.exhaust[4].prefix, 2, 17),
        "cell rates changed" => (reservoir.supply, 2, nothing);
        idle = () -> step!(run..., 0),
    )
    wind = (; velocities = [(0.3, -0.2, 0.1)], neutral_cell_transport = :ballistic_periodic)
    check_sources(
        25 => source(UNIT, 1 / 32),
        26 => source(UNIT, law),
        41 => source(UNIT, 1 / 32; drain...),
        45 => source(UNIT, 1 / 32; feed...),
        50 => source(UNIT, law; wind..., drain..., feed...),
    )
    exhaust = (; neutral_cell_exhaust = fill(1 / 2, 6))
    check_sources(
        27 => source(PLANE, 1 / 8),
        52 => source(PLANE, table((0, 1), (1 / 8, 1 / 8)); wind..., exhaust...),
    )
    run = source(UNIT, 1 / 32; feed..., drain...)()
    foreach(_ -> step!(run..., 1 / 16), 1:2)
    check_damage(
        run,
        "cell exhaust configuration differs" => put(nothing, :cell_exhaust_configuration),
        "cell supply configuration differs" => put(nothing, :cell_supply_configuration),
        "primary differs from RNG replay" => put(Xoshiro(1), :cell_batch_rng_before),
    )
end

@testset "A cell cannot drain three quarters of its supply at exposure one" begin
    pulse = (times = (0, 1 / 4), rates = (4, 4))
    run = started(
        UNIT,
        together(UNIT, [(1 / 8,)]; speed = 0);
        neutral_cells = stock(fill(8, 4)),
        neutral_cell_exhaust = fill(pulse, 4),
        cross_section = 0,
        E_iz = 0,
    )
    foreach(_ -> step!(run..., 1 / 8), 1:3)
    changed = put(Q(6), :cell_exhaust_phase, :total, 1)
    balanced = put(Q(2), :cell_exhaust_phase, :opening, 1)
    check_damage(run, "integrated exposure" => (balanced ∘ changed))
end

@testset "Invalid neutral cells are refused" begin
    species = together(UNIT, spread(2))
    cells = stock((1, 2, 3, 4))
    start(; options...) = ionizing(UNIT, species; cross_section = 1, E_iz = 1, options...)
    start4(; options...) = start(; neutral_cells = cells, options...)
    changed(row) = [cells[1:3]; [row]]
    bath = (inventory = 1, velocity = (0, 0, 0), thermal_energy = 1)
    check_inputs(
        "choose neutral_cells or neutral_cell_baths" =>
            () -> start4(; neutral_cell_baths = fill(bath, 4)),
        "neutral_cell_transport requires neutral_cells" =>
            () -> start(; neutral_cell_transport = :ballistic_periodic),
        "neutral_cell_supply requires neutral_cells" =>
            () -> start(; neutral_cell_supply = fill(1, 4)),
        "neutral_cell_exhaust requires neutral_cells" =>
            () -> start(; neutral_cell_exhaust = fill(1, 4)),
        "requires its own reaction source" => () -> start4(; neutral_inventory = 1),
        "requires its own reaction source" => () -> start4(; neutral_velocity = (1, 0, 0)),
        "requires a tuple, vector or grid-shaped array" => () -> start(; neutral_cells = 3),
        "requires one entry per periodic grid cell" => () -> start(; neutral_cells = cells[1:3]),
        "needs an inventory and a velocity" =>
            () -> start(; neutral_cells = changed((; inventory = 1))),
        "neutral cell inventory must be finite" =>
            () -> start(; neutral_cells = changed(cell(-1, (0, 0, 0)))),
        "inventory must survive conversion" =>
            () -> start(; neutral_cells = changed(cell(big"1e-400", (0, 0, 0)))),
        "three real components" => () -> start(; neutral_cells = changed(cell(1, (0, 0)))),
        "must be :ballistic_periodic" => () -> start4(; neutral_cell_transport = :fluid),
        "requires a common cell velocity" =>
            () -> start4(; neutral_cell_transport = :ballistic_periodic),
        "one entry per periodic grid cell" => () -> start4(; neutral_cell_supply = fill(1, 3)),
        "neutral_cell_supply must be finite" => () -> start4(; neutral_cell_supply = [1, 1, 1, -1]),
        "neutral_cell_exhaust must be a finite nonnegative real" =>
            () -> start4(; neutral_cell_exhaust = [1, 1, 1, "1"]),
        "schedule requires times and rates" =>
            () -> start4(; neutral_cell_exhaust = fill((; times = (0, 1)), 4)),
        "schedule needs nonnegative rates" =>
            () -> start4(; neutral_cell_supply = fill((times = (0, 1), rates = (1, -1)), 4)),
    )
end

@testset "A cold cell cannot regain a previous drain" begin
    pulse = (times = (0, 1 / 64), rates = (64, 64))
    function fresh()
        species = together(UNIT, [(1 / 8,)]; speed = 0)
        species[1].v[2][1] = 1
        return started(
            UNIT,
            species;
            rng = Xoshiro(12),
            neutral_cells = stock([8, 0, 0, 0], fill((0, 0, 0), 4)),
            neutral_cell_exhaust = (pulse, nothing, nothing, nothing),
            cross_section = 1 / 4,
            E_iz = 1 / 8,
        )
    end
    function undo_drain(record)
        phase = record.cell_exhaust_phase
        total, opening = copy(phase.total), copy(phase.opening)
        total[1], opening[1] = 0, 8
        return (; record..., cell_exhaust_phase = (; phase..., total, opening))
    end
    run = fresh()
    foreach(_ -> step!(run..., 1 / 64), 1:2)
    @test diagnostics(run).remaining_weight == [4, 0, 0, 0]
    check_damage(run, "first cold cell reservoir interval" => undo_drain)
    # The next draw is 0.550. Eight donors would produce a birth and
    # four do not, so a spurious refund would change the ID sequence.
    step!(run..., 1 / 8)
    @test (first(run).last.events, first(run).nextid) == (0, 3)
    check_damage(run, "earlier cold cell drain" => undo_drain)
end

@testset "Transport history includes the first cell translation" begin
    run = started(
        UNIT,
        together(UNIT, spread(1));
        neutral_cells = stock([2, 0, 2, 0], fill((1, 0, 0), 4)),
        neutral_cell_transport = :ballistic_periodic,
        cross_section = 0,
        E_iz = 0,
    )
    step!(run..., 1 / 4)
    step!(run..., 1 / 8)
    # The second shift maps both the correct opening and its reversal
    # to uniform stock. The first displacement fixes the opening exactly.
    @test diagnostics(run).transport.before_weight == [0, 2, 0, 2]
    check_damage(run, "first cold cell reservoir interval" => put(reverse, :cell_transport_opening))
end

@testset "A periodic translation leaves stock on its own row" begin
    g = FourierGrid((4, 2), (1.0, 1.0))
    function fresh()
        return started(
            g,
            together(g, [(1 / 8, 3 / 4)]; speed = 0);
            neutral_cells = [cell(j == 1 ? 8 : 0, (1, 0, 0)) for j = 1:8],
            neutral_cell_transport = :ballistic_periodic,
            cross_section = CERTAIN,
            E_iz = 1 / 8,
        )
    end
    run = fresh()
    foreach(_ -> step!(run..., 1 / 4), 1:3)
    @test diagnostics(run).remaining_weight == [0, 0, 0, 8, 0, 0, 0, 0]
    # Both changes agree with the last x translation and keep the total
    # stock, but no translation could have put it on the second row.
    swap(rows) = circshift(rows, 4)
    damaged = put(swap, :cell_transport_opening) ∘ put(swap, :cell_reservoir_phase, :opening)
    check_damage(run, "net source budget" => damaged)
    # On the next turn the stock reaches the electron's x coordinate.
    # Moving it to the electron's row would force a birth.
    step!(run..., 1 / 4)
    @test (run[1].last.events, run[1].nextid) == (0, 3)
end

@testset "Transport alone cannot concentrate a moving cold gas" begin
    g = FourierGrid((4, 2), (1.0, 1.0))
    wind = (1, 0, 0)
    for first_row in ([1, 1, 1, 1], [1, 7 / 8, 9 / 8, 1]), moments in (false, true)
        # The second row has a broader range but cannot mix with the first.
        weights = [first_row; 4; 0; 4; 0]
        gas = if moments
            (
                neutral_cell_baths = [
                    (inventory = w, velocity = wind, thermal_energy = 0) for w in weights
                ],
                neutral_cell_bath_transport = :ballistic_moments,
            )
        else
            (
                neutral_cells = stock(weights, fill(wind, 8)),
                neutral_cell_transport = :ballistic_periodic,
            )
        end
        run = started(
            g,
            together(g, [(1 / 8, 1 / 8)]; speed = 0);
            gas...,
            rng = Xoshiro(17),
            cross_section = 0.15,
            E_iz = 1 / 8,
        )
        foreach(_ -> step!(run..., 1 / 4), 1:3)
        @test iszero(first(run).total.events)
        # Change the opening and closing weights together so that the last
        # one-cell shift, regional budgets and final random draw still agree.
        function concentrate(saved)
            bad = deepcopy(saved)
            before = Q[1, 0, 2, 1]
            after = circshift(before, 1)
            if moments
                parcel(w) = (mass = 5w, energy = 5w / 2, momentum = (5w, Q(0), Q(0)))
                bad.cell_bath_transport_opening[1:4] .= parcel.(before)
                bad.cell_bath_remaining[1:4] .= parcel.(after)
            else
                bad.cell_transport_opening[1:4] .= before
                bad.cell_reservoir_phase.opening[1:4] .= after
            end
            return bad
        end
        check_damage(run, "concentrate" => concentrate)
        # Draw 0.3626 exceeds 1-exp(-0.3) but falls below 1-exp(-0.6).
        step!(run..., 1 / 4)
        @test (first(run).last.events, first(run).nextid) == (0, 3)
    end
end

@testset "Cold mixing respects periodic jumps and the transport clock" begin
    wind = (1, 0, 0)
    weights = [1, 1, 2, 2]
    for moments in (false, true)
        gas = if moments
            (
                neutral_cell_baths = [
                    (inventory = w, velocity = wind, thermal_energy = 0) for w in weights
                ],
                neutral_cell_bath_transport = :ballistic_moments,
            )
        else
            (
                neutral_cells = stock(weights, fill(wind, 4)),
                neutral_cell_transport = :ballistic_periodic,
            )
        end
        run = started(
            UNIT,
            together(UNIT, [(3 / 8,)]; speed = 0);
            gas...,
            rng = Xoshiro(17),
            cross_section = 0.3,
            E_iz = 1 / 8,
        )
        foreach(_ -> step!(run..., 1 / 4), 1:3)
        @test iszero(first(run).total.events)
        function rearrange(saved, permutation)
            bad = deepcopy(saved)
            if moments
                before = bad.cell_bath_transport_opening
                after = bad.cell_bath_remaining
            else
                before = bad.cell_transport_opening
                after = bad.cell_reservoir_phase.opening
            end
            before .= before[permutation]
            after .= deepcopy(circshift(before, 1))
            return bad
        end
        # Swapping the end cells doubles the sum of absolute jumps. A
        # one-cell rotation also preserves every jump, but the plateau
        # cannot arrive there without mixing in the two elapsed intervals.
        check_damage(
            run,
            "cold cell variation" => (s -> rearrange(s, [4, 2, 3, 1])),
            "transport clock" => (s -> rearrange(s, [2, 3, 4, 1])),
        )
        # The fourth draw is 0.3626, between 1-exp(-0.3) and 1-exp(-0.6).
        step!(run..., 1 / 4)
        @test (first(run).last.events, first(run).nextid) == (0, 3)
    end
end

@testset "A cold projection can lose contrast without following a whole-cell shift" begin
    g = FourierGrid((4, 3), (1.0, 1.5))
    wind = (-0.3, 1.0, 0.0)
    weights = [j / 16 for j = 1:12]
    function fresh(moments)
        gas = if moments
            (
                neutral_cell_baths = [
                    (inventory = w, velocity = wind, thermal_energy = 0) for w in weights
                ],
                neutral_cell_bath_transport = :ballistic_moments,
            )
        else
            (
                neutral_cells = stock(weights, fill(wind, 12)),
                neutral_cell_transport = :ballistic_periodic,
            )
        end
        return started(g, together(g, [(0.0, 0.0)]); gas..., cross_section = 0, E_iz = 0)
    end
    for moments in (false, true)
        run = fresh(moments)
        for dt in (0.125, 0.75, 0.02, 1.0, 1 / 3)
            step!(run..., dt)
            restored = fresh(moments)
            H._restore_checkpoint_state!(restored..., H._checkpoint_state(run...))
            @test electrostatic_diagnostics(restored...) == electrostatic_diagnostics(run...)
        end
    end
end

@testset "A fraction of a cell mixes some but not all of a cold plateau" begin
    wind = (1, 0, 0)
    weights = [1, 1, 2, 2]
    for moments in (false, true), flat in (false, true)
        gas = if moments
            (
                neutral_cell_baths = [
                    (inventory = w, velocity = wind, thermal_energy = 0) for w in weights
                ],
                neutral_cell_bath_transport = :ballistic_moments,
            )
        else
            (
                neutral_cells = stock(weights, fill(wind, 4)),
                neutral_cell_transport = :ballistic_periodic,
            )
        end
        run = started(
            UNIT,
            together(UNIT, [(5 / 8,)]; speed = 0);
            gas...,
            rng = Xoshiro(flat ? 51 : 430),
            cross_section = 0.3,
            E_iz = 1 / 8,
        )
        for dt in (1 / 32, 1 / 32, 1 / 4)
            step!(run..., dt)
        end
        @test iszero(first(run).total.events)
        # Two eighth-cell shifts have reduced the contrast. Both edits
        # preserve the total, bounds, final shift and last random choice.
        function replace_plateau(s)
            bad = deepcopy(s)
            data = flat ? fill(Q(3, 2), 4) : Q.(weights)
            if moments
                before, after = bad.cell_bath_transport_opening, bad.cell_bath_remaining
                parcel(w) = (mass = 5w, energy = 5w / 2, momentum = (5w, Q(0), Q(0)))
                @test before[1] == parcel(Q(79, 64))
                before .= parcel.(data)
            else
                before, after = bad.cell_transport_opening, bad.cell_reservoir_phase.opening
                @test before[1] == Q(79, 64)
                before .= data
            end
            after .= deepcopy(circshift(before, 1))
            return bad
        end
        check_damage(run, "cold cell contrast" => replace_plateau)
        step!(run..., 1 / 4)
        @test (first(run).last.events, first(run).nextid) == (flat ? (0, 3) : (1, 5))
    end
end

@testset "Fractional transport mixes a plateau in the direction of the drift" begin
    weights = [1, 1, 2, 2]
    for moments in (false, true), direction in (-1, 1)
        wind = (direction, 0, 0)
        gas = if moments
            (
                neutral_cell_baths = [
                    (inventory = w, velocity = wind, thermal_energy = 0) for w in weights
                ],
                neutral_cell_bath_transport = :ballistic_moments,
            )
        else
            (
                neutral_cells = stock(weights, fill(wind, 4)),
                neutral_cell_transport = :ballistic_periodic,
            )
        end
        run = started(
            UNIT,
            together(UNIT, [(5 / 8,)]; speed = 0);
            gas...,
            rng = Xoshiro(430),
            cross_section = 0.3,
            E_iz = 1 / 8,
        )
        for dt in (1 / 32, 1 / 32, 1 / 4)
            step!(run..., dt)
        end
        @test iszero(first(run).total.events)
        # Two eighth-cell shifts in the opposite direction preserve the
        # histogram, variation, squared loss and distance from the seeds.
        # Apply the correct last shift to the altered opening.
        function reverse_drift(s)
            bad = deepcopy(s)
            reverse = (-direction // 8,)
            data = shifted(shifted(Q.(weights), reverse), reverse)
            if moments
                before, after = bad.cell_bath_transport_opening, bad.cell_bath_remaining
                parcel(w) = (mass = 5w, energy = 5w / 2, momentum = (5direction * w, Q(0), Q(0)))
                before .= parcel.(data)
            else
                before, after = bad.cell_transport_opening, bad.cell_reservoir_phase.opening
                before .= data
            end
            after .= deepcopy(circshift(before, direction))
            return bad
        end
        check_damage(run, "cold cell drift" => reverse_drift)
        # The fourth uniform draw separates the two possible hazards for
        # masses 65/64 and 79/64.
        step!(run..., 1 / 4)
        @test (first(run).last.events, first(run).nextid) == (direction > 0 ? (1, 5) : (0, 3))
    end
end

@testset "Periodic transport cannot create alternating mass" begin
    g = FourierGrid((8,), (1.0,))
    wind = (1, 0, 0)
    weights = [1, 1, 1, 2, 1, 1, 4, 3]
    for moments in (false, true), cell in (5, 6)
        gas = if moments
            (
                neutral_cell_baths = [
                    (inventory = w, velocity = wind, thermal_energy = 0) for w in weights
                ],
                neutral_cell_bath_transport = :ballistic_moments,
            )
        else
            (
                neutral_cells = stock(weights, fill(wind, 8)),
                neutral_cell_transport = :ballistic_periodic,
            )
        end
        run = started(
            g,
            together(g, [((2cell - 1) / 16,)]; speed = 0, weight = 1 / 32);
            gas...,
            rng = Xoshiro(17),
            cross_section = 3 / 8,
            E_iz = 1 / 8,
        )
        for dt in (1 / 16, 1 / 16, 1 / 8)
            step!(run..., dt)
        end
        @test iszero(first(run).total.events)
        # Two half-cell shifts give this opening. Swapping cells 3 and 4
        # preserves the histogram, both jump norms and the distance to
        # the shifted seeds, but raises the alternating sum from 0 to 1/2.
        function swap(s)
            bad = deepcopy(s)
            row = Q[11, 6, 4, 5, 6, 5, 7, 12] ./ 4
            if moments
                before, after = bad.cell_bath_transport_opening, bad.cell_bath_remaining
                @test map(x -> x.mass, before) == 5row
            else
                before, after = bad.cell_transport_opening, bad.cell_reservoir_phase.opening
                @test before == row
            end
            before[3], before[4] = before[4], before[3]
            after .= deepcopy(circshift(before, 1))
            return bad
        end
        check_damage(run, "alternating cold cell mass" => swap)
        # The fourth draw, 0.3626, lies between the hazards for 1 and 5/4.
        step!(run..., 1 / 8)
        @test (first(run).last.events, first(run).nextid) == (cell == 5 ? (0, 3) : (1, 5))
    end
end

@testset "Only earlier sources in the same row can affect a pre-translation opening" begin
    g = FourierGrid((8, 2), (1.0, 1.0))
    cells = stock(repeat([1, 1, 1, 2, 1, 1, 4, 3], 2), fill((1, 0, 0), 16))
    delayed = (times = (1 / 8, 1 / 4), rates = (1, 1))
    for source in (:latest, :other_row)
        rates = [j == 1 ? delayed : j == 9 && source == :other_row ? 4 : nothing for j = 1:16]
        run = started(
            g,
            together(g, [(9 / 16, 1 / 4)]; speed = 0, weight = 1 / 32);
            neutral_cells = cells,
            neutral_cell_transport = :ballistic_periodic,
            neutral_cell_supply = rates,
            rng = Xoshiro(17),
            cross_section = 3 / 16,
            E_iz = 1 / 8,
        )
        for dt in (1 / 16, 1 / 16, 1 / 8)
            step!(run..., dt)
        end
        @test diagnostics(run).supply.total.added_weight[1] == 1 // 8
        function swap(s)
            bad = deepcopy(s)
            before = bad.cell_transport_opening
            after = bad.cell_reservoir_phase.opening
            before[3], before[4] = before[4], before[3]
            after[4], after[5] = after[5], after[4]
            return bad
        end
        check_damage(run, "alternating cold cell mass" => swap)
        step!(run..., 1 / 8)
        @test (first(run).total.events, first(run).nextid) == (0, 3)
    end
end

@testset "Reactive inventory stays within each row's transport budget" begin
    for kind in (:stock, :moments, :disconnected)
        g = FourierGrid((4, 2), (1.0, 1.0))
        w = kind == :disconnected ? [0.5, 0, 0, 2, 0, 0, 0, 0] : [1, 1, 1, 1, 0, 0, 0, 0]
        cells = stock(w, fill((1, 0, 0), 8))
        settings = if kind == :stock
            (; neutral_cells = cells, neutral_cell_transport = :ballistic_periodic)
        else
            (;
                neutral_cell_baths = [(; c..., thermal_energy = 0) for c in cells],
                neutral_cell_bath_transport = :ballistic_moments,
            )
        end
        run = started(
            g,
            together(g, [(1 / 8, 1 / 4)]; speed = 0, weight = 1 / 4);
            settings...,
            cross_section = CERTAIN,
            E_iz = 0,
            rng = Xoshiro(9),
        )
        for _ = 1:3
            step!(run..., 1 / 4)
        end
        # Translate the same changed stock by a full cell for the latest
        # interval. The mass removed at earlier births cannot change rows.
        function transfer(s)
            bad = deepcopy(s)
            if kind == :stock
                before = bad.cell_transport_opening
                after = bad.cell_reservoir_phase.opening
                before[2] += before[3]
                before[3] = Q(0)
                after[3] += after[4]
                after[4] = Q(0)
            else
                i = kind == :disconnected ? 7 : 2
                parcel(m) = (mass = m, energy = m / 2, momentum = (deepcopy(m), Q(0), Q(0)))
                before = bad.cell_bath_transport_opening
                after = bad.cell_bath_remaining
                before[i] = parcel(before[i].mass + before[3].mass)
                before[3] = parcel(Q(0))
                after[i+1] = parcel(after[i+1].mass + after[4].mass)
                after[4] = parcel(Q(0))
            end
            return bad
        end
        message = kind == :disconnected ? "region's mass" : "concentrate or dilute"
        check_damage(run, message => transfer)
        step!(run..., 1 / 4)
        @test first(run).last.events == 1
        @test first(run).nextid == (kind == :disconnected ? 7 : 11)
    end
end
