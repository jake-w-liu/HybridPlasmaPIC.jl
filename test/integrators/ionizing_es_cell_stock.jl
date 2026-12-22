# Neutral matter at rest or in motion in the cells of the grid. Particles that react take it from
# their cell, and it moves, grows and drains between the reactions.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
include("support/ionizing.jl")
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

const PULSE = (times = (1 / 64, 1 / 16, 1 / 8), rates = (0, 2, 0))
const STEPS = (1 / 16, 1 / 8)
# The integrals of the pulse over the two steps.
amount(::Nothing, k) = Q(0)
amount(rate::Real, k) = Q(rate) * Q(STEPS[k])
amount(::NamedTuple, k) = (Q(3 // 64), Q(1 // 16))[k]
# Matter of constant density in each cell overlaps two cells after a shift along an axis.
function shifted(w, shift)
    for (d, s) in enumerate(shift)
        whole = floor(Int, s)
        by(k) = ntuple(axis -> axis == d ? k : 0, ndims(w))
        w = (1 + whole - s) .* circshift(w, by(whole)) .+ (s - whole) .* circshift(w, by(whole + 1))
    end
    return w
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
    bits(q) = ndigits(numerator(q); base = 2) + ndigits(denominator(q); base = 2)
    @test maximum(bits, diagnostics(run).remaining_weight) <= 400
end

@testset "Supply comes before the reactions and exhaust after them" begin
    options = (; cross_section = CERTAIN, E_iz = 0, neutral_cells = stock((0, 0, 3, 1)))
    rates = (; neutral_cell_supply = (0, 16, 0, 0), neutral_cell_exhaust = (8, 8, 8, 0))
    run = started(UNIT, together(UNIT, [(1 / 4,), (1 / 2,)]); options..., rates...)
    step!(run..., 1 / 8)
    # The second cell receives two, gives one and loses half of the rest, like the third.
    @test diagnostics(run).remaining_weight == [0, 1 // 2, 1, 1]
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
        "neutral_cell_supply must be finite" =>
            () -> start4(; neutral_cell_supply = [1, 1, 1, -1]),
        "neutral_cell_exhaust must be a finite nonnegative real" =>
            () -> start4(; neutral_cell_exhaust = [1, 1, 1, "1"]),
        "schedule requires times and rates" =>
            () -> start4(; neutral_cell_exhaust = fill((; times = (0, 1)), 4)),
        "schedule needs nonnegative rates" => () -> start4(;
            neutral_cell_supply = fill((times = (0, 1), rates = (1, -1)), 4),
        ),
    )
end
