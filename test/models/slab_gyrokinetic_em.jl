# Pair collisions and free energy of gyrocentres in an electromagnetic slab. The laws are
# stated in docs/SLAB_GYROKINETIC.md. slab_gyrokinetic_pic.jl compares the fields and the
# motion with their equations.
include("support/slab_gyrokinetic_em.jl")

each(f, species) = [f(p, i) for p in species for i in eachindex(p.mu)]
totals(labels, values) = [sum(values[findall(==(x), labels)]) for x in unique(labels)]

# Exact kinetic energy, magnetic energy and parallel momentum.
function ledger(st, species)
    energies = each(species) do p, i
        return Q(p.weight[i]) * (Q(p.m) * Q(p.vpar[i])^2 / 2 + Q(p.mu[i]) * Q(B0))
    end
    momenta = each((p, i) -> Q(p.weight[i]) * Q(p.m) * Q(p.vpar[i]), species)
    return [sum(energies), st.electromagnetic.report[].magnetic_energy, sum(momenta)]
end

# The changes of these three by the collisions, with the bound or the transfer that follows
# them in the receipt, and all counts of the receipt.
function collision_work(st)
    r = st.pair.report[]
    r = hasproperty(r, :total) ? r.total : r
    parts = [getfield(r, i) for i = 1:nfields(r)]
    counts = [n for part in parts if !(part isa Rational) for n in part]
    return filter(part -> part isa Rational, parts), counts
end

# At rest, the time is too short for any motion, and the pairs share their energy with the
# magnetic field. In flight there are no fields, and each marker keeps its speed until the next
# exchange. The last number is the largest difference between a receipt and the change of the
# state.
const AT_REST = (FIELDS, 2.0^-70, 0)
const IN_FLIGHT = ((; permittivity = 2.0^80, permeability = 2.0^-80), 1.0, 1e-20)

# The number is the format of the checkpoint. The name belongs to the change of the kinetic
# energy in the diagnostics.
const HEATING, WORK = :last_perpendicular_collision_rounding, :last_parallel_collision_kinetic_work
const CASES = [
    ("perpendicular energies", 16, HEATING, HEAT),
    ("weighted perpendicular energies", 16, HEATING, (; HEAT..., WEIGHTED...)),
    ("perpendicular energies across populations", 16, HEATING, (; HEAT..., CROSS...)),
    ("equal rings", 17, nothing, FIXED),
    ("weighted rings", 30, :last_parallel_collision_rounding, (; FIXED..., WEIGHTED...)),
    ("coupled rings", 31, WORK, COUPLED),
    ("weighted coupled rings", 31, WORK, (; COUPLED..., WEIGHTED...)),
    ("coupled rings across populations", 32, WORK, (; COUPLED..., CROSS...)),
    ("channels of coupled rings", 33, WORK, (; COUPLED..., CHANNEL...)),
]

@testset "The exchange of $(first(case)) keeps momentum and energy" for case in CASES
    _, format, name, options = case
    cross = haskey(options, :pair_collision_populations)
    joint = cross || format == 33
    # Markers with one label may form pairs.
    labels = [(joint && k < 3 ? 1 : k, COLUMNS[k][i]) for k = 1:3 for i = 1:4]
    accepted = magnetic = 0
    for (fields, dt, drift) in (AT_REST, IN_FLIGHT)
        # Weighted rings keep their potential, so the next step solves it for a current that the
        # exchange has rounded. This moves each speed by at most one unit in its last place. All
        # speeds are below eight and all loads together below 24.
        tolerance = format == 30 && dt < 1 ? 24 * 8 * eps(4.0) : drift
        st, species = model((; options..., fields..., collision_rng = Xoshiro(4)))
        @test H._sg_checkpoint_schema(st) == format
        @test H._sg_configuration(st).pair_collision_rate == 2.0^90
        # The first step also settles the last bits of the vector potential. The laws with rings
        # draw half of the pairs, so one step may not show an exchange.
        step!(st, species, dt)
        for _ = 1:(format == 16 ? 1 : 3)
            before, velocity = ledger(st, species), canonical(st)
            height, speed = each((p, i) -> p.X[3][i], species), each((p, i) -> p.vpar[i], species)
            heat() = each((p, i) -> Q(p.weight[i]) * Q(p.mu[i]) * Q(B0), species)
            warmth = heat()
            step!(st, species, dt)
            # Both sums are rounded once, below twice the length of the box.
            shift = each((p, i) -> p.X[3][i], species) - mod.(height + dt * speed, L[3])
            @test maximum(abs, shift) <= eps(2L[3])
            parts, counts = collision_work(st)
            @test all(abs.(ledger(st, species) - before - parts[1:3]) .<= tolerance)
            energy = slab_gyrokinetic_diagnostics(st, species).energy
            if name !== nothing
                @test energy[name] == parts[1]
                @test abs(energy.last_mover_energy_change) <= tolerance
            end

            if format == 16
                # In flight, the two populations stay together in one column only.
                @test counts == fill(cross ? (dt < 1 ? 4 : 2) : 5, 2)
                @test canonical(st) == velocity
                change = heat() - warmth
                @test maximum(abs, totals(labels, change)) <= 1e-12
                @test 0 < sum(abs, change) / 2 <= parts[4] + 1e-12
                continue
            end
            moved = canonical(st) .!= velocity
            load = each((p, i) -> Q(p.m) * Q(p.weight[i]), species)
            sums(power, v) = totals(labels, load .* v .^ power)
            @test heat() == warmth
            # Equal weights swap their velocities. All others are rounded, below a load of six
            # and a speed of eight.
            slip = sums(1, canonical(st)) - sums(1, velocity)
            @test maximum(abs, slip) <= (format == 17 ? 0 : 6eps(8.0))
            gain = maximum(abs, sums(2, canonical(st)) - sums(2, velocity))
            @test dt < 1 || gain <= 1e-12
            taken, drawn, spared = format == 17 ? (counts[2], counts[2], 0) : counts[(end-2):end]
            @test count(moved) == 2taken
            @test (drawn, spared) == (taken, 0)
            accepted += taken
            if format >= 31
                magnetic += dt < 1 ? abs(parts[2]) : 0
                @test abs(parts[1] + parts[2]) <= parts[4] <= 4096eps()
                @test energy.last_parallel_collision_magnetic_work == parts[2]
                @test energy.last_parallel_collision_residual == parts[1] + parts[2]
                @test sum(slip) == parts[5]
            end
            if format == 33
                r = st.pair.report[]
                channel = only(r.cross_population)
                changed = (count(moved[1:8]), count(moved[9:12]))
                @test channel.populations == (1, 2)
                @test 2 .* (channel.work.accepted, r.same_population.accepted) == changed
            end
        end
    end
    # Coupled rings change the current and the magnetic energy.
    @test format == 16 || accepted > 0
    @test format < 31 || magnetic > 0
end

# Shares of a Maxwellian in the bins between the cuts. The normal distribution function is
# 0.158655253931457 at -1, 0.691462461274013 at 1/2 and 0.977249868051821 at 2.
const SPEED_SHARES = (0.158655253931457, 0.532807207342556, 0.285787406777808, 0.022750131948179)
const HEAT_SHARES = (1 - exp(-0.5), exp(-0.5) - exp(-2), exp(-2))

# Entropy of the markers of population k relative to a uniform Maxwellian of the same number.
function entropy(p, k)
    heavy = findall(>(0), p.weight)
    speeds = (p.vpar .- DRIFTS[k]) .* sqrt(p.m / TEMPERATURES[k])
    heats = p.mu .* B0 ./ TEMPERATURES[k]
    bins = map(heavy) do i
        cell = floor.(Int, getindex.(p.X, i) .* CELLS ./ L)
        return cell, count(<=(speeds[i]), SPEED_CUTS) + 1, count(<=(heats[i]), HEAT_CUTS) + 1
    end
    numbers = totals(bins, p.weight[heavy])
    shares = [SPEED_SHARES[v] * HEAT_SHARES[h] / prod(CELLS) for (_, v, h) in unique(bins)]
    return sum(numbers .* log.(numbers ./ (sum(numbers) .* shares)))
end
function free_energy(st, species)
    energy = slab_gyrokinetic_diagnostics(st, species).energy
    particles = sum(TEMPERATURES .* Tuple(entropy.(species, 1:3)))
    return particles + energy.polarization + energy.vacuum_electric + energy.magnetic
end

const FREE_CASES = [
    ("no collisions", (;), 2.0^-4),
    ("perpendicular exchange", HEAT, 2.0^-4),
    ("equal rings", FIXED, 2.0^-70),
    ("coupled rings", COUPLED, 2.0^-4),
]

@testset "The free energy follows the entropy with $(first(case))" for case in FREE_CASES
    _, options, dt = case
    parallel = haskey(options, :pair_collision_law)
    st, species = model((; options..., FREE...))
    @test H._sg_checkpoint_schema(st) == (parallel ? 34 : 28)
    point = haskey(options, :electromagnetic_gyroaverage) ? POINT : (;)
    calm, twins = model((; point..., FREE...); moments = rings(options))
    before = free_energy(st, species)
    foreach(run -> step!(run..., dt), ((st, species), (calm, twins)))
    after = free_energy(st, species)
    f = slab_gyrokinetic_diagnostics(st, species).free_energy
    @test collect(Float64.(f.relative_entropy)) ≈ entropy.(species, 1:3) rtol = 1e-12
    @test Float64(f.total) ≈ after rtol = 1e-12
    @test Float64(f.cumulative_change) ≈ after - before atol = 1e-9

    opening, mover, closing = f.opening_collision, f.mover, f.closing_collision
    free = slab_gyrokinetic_diagnostics(calm, twins).free_energy.mover
    @test opening.free_energy + mover.free_energy + closing.free_energy == f.cumulative_change
    @test mover.kinetic_and_field_energy == free.kinetic_and_field_energy
    work = opening.kinetic_and_field_energy + closing.kinetic_and_field_energy
    changes = st.pair === nothing ? zeros(Rational{BigInt}, 3) : first(collision_work(st))
    @test work == changes[1] + changes[2]
    @test any(!iszero, closing.relative_entropy) == (st.pair !== nothing)
    if parallel
        # The rings only exchange parallel velocities, and only after the motion.
        gain = entropy.(species, 1:3) - entropy.(twins, 1:3)
        @test collect(Float64.(closing.relative_entropy)) ≈ gain atol = 1e-12
        @test (mover.free_energy, opening.free_energy) == (free.free_energy, 0)
        @test (closing.parallel_kinetic, closing.magnetic) == (changes[1], changes[2])
        @test all(iszero, (closing.perpendicular_kinetic, closing.polarization, closing.electric))
    end
end

@testset "The parts of the collision laws and of the entropy are accurate" begin
    # A pair that changes its state an odd number of times ends in the other state. The number
    # of changes has a Poisson distribution, here with the mean 3/4.
    st, _ = build((; COUPLED..., pair_collision_rate = 1.5))
    odd = sum(n -> exp(-0.75) * 0.75^n / factorial(n), 1:2:19)
    @test H._sg_collision_law(Float64, st.pair, 0.5) ≈ odd rtol = 4eps()

    # Weights of 1 and 3 reflect the speeds 1/4 and 3/4 at their mean 5/8. The potential shifts
    # them by 3/5, and the receipt holds the rounding of the shifted speeds.
    exchange(a, b, shift) = H._sg_weighted_ring_exchange(a, b, 1.0, 3.0, 2.0, shift)
    energy(a, b) = Q(Float64(Q(a) - 3 // 5))^2 + 3Q(Float64(Q(b) - 3 // 5))^2
    r = exchange(0.25, 0.75, big(3) // 5)
    momentum(a, b) = 2Q(Float64(Q(a) - 3 // 5)) + 6Q(Float64(Q(b) - 3 // 5))
    @test (r.a, r.b, r.rounding) == (1, 0.5, energy(1, 0.5) - energy(0.25, 0.75))
    @test r.momentum == momentum(1, 0.5) - momentum(0.25, 0.75)
    @test !iszero(r.rounding)
    # Without a potential the speeds 1/10 and 7/10 reflect at 11/20. Both results are rounded, and
    # the momentum with them. The last pair overflows.
    r = exchange(0.1, 0.7, big(0) // 1)
    @test [r.a, r.b] ≈ [1, 0.4] rtol = 4eps()
    @test r.momentum == 2(Q(r.a) - Q(0.1)) + 6(Q(r.b) - Q(0.7)) != 0
    @test exchange(floatmax(), -floatmax(), big(0) // 1) === nothing
    # A whole call in a uniform potential, which shifts the first population by 3/5 again. The
    # receipt adds the changes of the rounded energies.
    st, species = model((; FIXED..., WEIGHTED...))
    em, stage = st.electromagnetic, st.work.endpoint
    foreach((row, v) -> row.vpar .= v, stage, ((0.25, 0.75, 1.25, -2.75), SPEEDS[2:3]...))
    fill!(em.projected, 9 // 10)
    mechanical() =
        sum(1:3) do k
            shift = Q(CHARGES[k]) / Q(MASSES[k]) * 9 // 10
            speeds = [Q(Float64(Q(v) - shift)) for v in stage[k].vpar]
            load = Q.(MASSES[k] .* species[k].weight)
            return [sum(load .* speeds .^ 2) / 2, sum(load .* speeds)]
        end
    before = mechanical()
    r = H._sg_parallel_ring_pairs!(em, species, st._mu, stage, st.pair, 1.0)
    @test [r.kinetic_rounding, r.parallel_rounding] == mechanical() - before
    @test !iszero(r.kinetic_rounding)

    # The currents of two electrons with the weights 1 and 2 cancel those of two ions with the
    # same speeds. An exchange of the electrons leaves a rounding error, which no potential can
    # balance to a relative tolerance. An absolute one accepts it.
    function balanced(ampere_atol)
        rows = map(((1, 2), 1, 2)) do weights
            p = GyrocentreSet{Float64}(length(weights); q = length(weights) == 2 ? -1 : 1, m = 1)
            foreach(x -> x .= 0.5, p.X)
            p.weight .= weights
            p.mu .= (0.75, 6.75)[1:length(weights)]
            p.vpar .= getindex.(((0.1, 0.7),), weights)
            return p
        end
        settings = (; B0, nring = 4, FIELDS..., FIXED..., WEIGHTED..., ampere_atol)
        grid, collision_rng = FourierGrid(CELLS, L), Xoshiro(1)
        slab = init!(SlabGyrokineticPIC(grid, collect(rows); settings..., collision_rng))
        return sum(1:6) do _
            step!(slab, slab.owners, 2.0^-70)
            return last(slab.pair.report[].relaxed_pairs)
        end
    end
    @test_throws "failed its original kinetic Ampère row" balanced(0)
    @test balanced(1e-14) > 0

    # Markers of one weight at one place with one moment would only exchange their names.
    for options in (FIXED, COUPLED)
        st, species = build(options; moments = (1, 1, 1))
        velocity = canonical(init!(st, species))
        step!(st, species, 2.0^-70)
        @test last(st.pair.report[].relaxed_pairs) == 0 && canonical(st) == velocity
    end

    # Differences of the normal distribution function between the cuts.
    for (cuts, shares) in (
        () => [1.0],
        (0.5,) => [0.691462461274013, 0.308537538725987],
        (-2.0, -1.0) => [0.022750131948179, 0.135905121983278, 0.841344746068543],
        (0.0, 1.0, 2.0) => [0.5, 0.341344746068543, 0.135905121983278, 0.022750131948179],
    )
        @test Float64.(first(H._sg_free_probabilities(cuts, ()))) ≈ shares rtol = 1e-13
    end
    # A narrow bin next to zero holds its width times the density, 1/sqrt(2pi) or 1.
    speeds, heats = H._sg_free_probabilities((0.0, 1e-300), (1e-300,))
    @test Float64(speeds[2]) ≈ 1e-300 / sqrt(2pi) rtol = 4eps()
    @test Float64(heats[1]) ≈ 1e-300 rtol = 4eps()
    # The entropy a*log(a/b) - a + b of one bin, close to the reference and far from it.
    for ratio in (1.0, 1 + eps(), 1.1, 0.9, 1.25, 1e-200, 1e200)
        exact = 3 * (big(ratio) * log(big(ratio)) - ratio + 1)
        @test Float64(H._sg_free_relative_mass(3Q(ratio), Q(3))) ≈ exact rtol = 1e-14
    end
end

@testset "The partners and the order of the pairs are random" begin
    # Four markers of the first population and three of the last one share a cell. Their radii
    # are odd multiples of half the box, so their rings are equal.
    moments = ((1, 9, 25, 49), MOMENTS[2], 0.75 .* (1, 9, 25, 1))
    crowd = (; moments, columns = ((1, 1, 1, 1), COLUMNS[2:3]...))
    drawn(draw) = Set(reduce(vcat, [draw() for _ = 1:60]))
    within = Set([(1, i, j) for i = 1:4 for j = (i+1):4])
    union!(within, [(2, 1, 2), (2, 3, 4), (3, 1, 2), (3, 1, 3), (3, 2, 3)])
    st, species = model(COUPLED; crowd...)
    @test drawn(() -> H._sg_em_coupled_intrapopulation_pairs(st, species, st.pair)) == within

    st, species = model((; COUPLED..., pair_collision_populations = (1, 3)); crowd...)
    markers = Dict(1 => 1:4, 3 => 1:3)
    for (a, b) in ((1, 3), (3, 1))
        found = drawn(() -> H._sg_em_coupled_cross_pairs(st, species, st.pair, (a, b)))
        @test found == Set((a, i, b, j) for i in markers[a] for j in markers[b])
    end

    # The partners of the fixed rings follow from the velocities that they exchange.
    st, species = model(FIXED; crowd...)
    em, stage = st.electromagnetic, st.work.endpoint
    found = drawn() do
        old = [copy(row.vpar) for row in stage]
        H._sg_parallel_ring_pairs!(em, species, st._mu, stage, st.pair, 1.0)
        swapped(k, i, j) = stage[k].vpar[[i, j]] == old[k][[j, i]] != old[k][[i, j]]
        return [(k, i, j) for k = 1:3 for i = 1:4 for j = (i+1):4 if swapped(k, i, j)]
    end
    @test found == within

    # Two warm markers in a cell always form the same pair. Their rings differ, so an exchange
    # changes the field for the next one, and the result depends on the order.
    st, species = model(COUPLED)
    results = map(1:12) do _
        stage = deepcopy(st.work.endpoint)
        H._sg_em_coupled_ring_pairs!(st, stage, st.pair, 1.0; initial = nothing)
        return [row.vpar for row in stage]
    end
    @test !allequal(results)
end
