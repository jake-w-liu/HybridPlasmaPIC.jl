# Pair collisions and free energy of gyrocentres in an electromagnetic slab. The laws are
# stated in docs/SLAB_GYROKINETIC.md. slab_gyrokinetic_pic.jl compares the fields and the
# motion with their equations.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
const Q = H._exact_rational
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const CELLS, L, B0 = (3, 3, 3), (2.0, 2.0, 4.0), 1.5
const FIELDS = (; permittivity = 0.25, permeability = 0.5)

# Two neutral populations of two pairs in two columns, and a third one with a single pair, a
# cold marker and a tracer without weight. The rings of a pair have one half and three halves
# of the box as radii, so both cover the same points of the periodic plane. The speeds of a
# pair differ by the height of the box, so its markers meet again after a time of one.
const CHARGES, MASSES = (2, -1, 1), (3, 0.125, 1)
const MOMENTS = ((1, 9, 1, 9), (6, 54, 6, 54), (0.75, 6.75, 0, 0.75))
const SPEEDS = ((0.125, -3.875, 1.25, -2.75), (0.25, -3.75, 2.5, -1.5), (0.75, -3.25, 4.75, 0.75))
const EQUAL = ((0.5, 0.5, 0.5, 0.5), (4, 4, 4, 4), (4, 4, 4, 0))
const UNEQUAL = ((0.5, 1.5, 1, 2), (1, 3, 4, 8), (1, 3, 2, 0))
const COLUMNS = ((1, 1, 2, 2), (1, 1, 2, 2), (1, 1, 1, 1))

function build(options)
    species = map(1:3) do k
        p = GyrocentreSet{Float64}(4; q = CHARGES[k], m = MASSES[k])
        for i = 1:4
            place = ((0.75, 0.375, 0.5), (0.25, 0.25, 1.75))[COLUMNS[k][i]] .+ k ./ (8, 32, 8)
            foreach(d -> p.X[d][i] = place[d], 1:3)
        end
        p.mu .= MOMENTS[k]
        p.vpar .= SPEEDS[k]
        p.weight .= haskey(options, :pair_collision_weighting) ? UNEQUAL[k] : EQUAL[k]
        return p
    end
    active = get(options, :pair_collision_rate, 0) > 0 ? (; collision_rng = Xoshiro(1)) : (;)
    settings = (; B0, nring = 4, FIELDS..., active..., options...)
    return SlabGyrokineticPIC(FourierGrid(CELLS, L), species; settings...), species
end
model(options) = (run = build(options); init!(run...); run)

const RATE, WEIGHTED = (; pair_collision_rate = 2.0^90), (; pair_collision_weighting = :weighted)
const POINT = (; electromagnetic_gyroaverage = :zero_larmor)
const HEAT = (; POINT..., RATE...)
const FIXED = (; pair_collision_law = :fixed_ring_parallel, RATE...)
const COUPLED = (; pair_collision_law = :coupled_ring_parallel, RATE...)
const CROSS = (; pair_collision_populations = (2, 1))
const CHANNEL = (; pair_collision_channels = ((populations = (2, 1), rate = 2.0^90),))

each(f, species) = [f(p, i) for p in species for i in eachindex(p.mu)]
totals(labels, values) = [sum(values[findall(==(x), labels)]) for x in unique(labels)]
state(run...) = contents(H._checkpoint_state(run...))
canonical(st) = Q.(reduce(vcat, st.electromagnetic.canonical))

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

# A new model takes over the state with its random numbers and repeats the next step.
function check_transfer(options, format, st, species, dt)
    @test H._sg_checkpoint_schema(st) == format
    twin = build(options)
    H._restore_checkpoint_state!(twin..., H._checkpoint_state(st, species))
    @test isempty(differences(state(twin...), state(st, species)))
    foreach(run -> step!(run..., dt), ((st, species), twin))
    @test isempty(differences(state(twin...), state(st, species)))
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
    ("weighted rings", 18, :last_parallel_collision_rounding, (; FIXED..., WEIGHTED...)),
    ("coupled rings", 23, WORK, (; COUPLED..., WEIGHTED...)),
    ("coupled rings across populations", 24, WORK, (; COUPLED..., CROSS...)),
    ("channels of coupled rings", 25, WORK, (; COUPLED..., CHANNEL...)),
]

@testset "The exchange of $(first(case)) keeps momentum and energy" for case in CASES
    _, format, name, options = case
    cross = haskey(options, :pair_collision_populations)
    joint = cross || format == 25
    # Markers with one label may form pairs.
    labels = [(joint && k < 3 ? 1 : k, COLUMNS[k][i]) for k = 1:3 for i = 1:4]
    accepted = refused = 0
    for (fields, dt, tolerance) in (AT_REST, IN_FLIGHT)
        st, species = model((; options..., fields...))
        # The first step also settles the last bits of the vector potential.
        step!(st, species, dt)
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
        moved, load = canonical(st) .!= velocity, each((p, i) -> Q(p.m) * Q(p.weight[i]), species)
        sums(power, v) = totals(labels, load .* v .^ power)
        @test heat() == warmth
        @test sums(1, canonical(st)) == sums(1, velocity)
        gain = maximum(abs, sums(2, canonical(st)) - sums(2, velocity))
        @test dt < 1 || gain <= 1e-12
        taken, drawn, spared = format == 17 ? (counts[2], counts[2], 0) : counts[(end-2):end]
        @test count(moved) == 2taken && drawn == taken + spared
        accepted, refused = accepted + taken, refused + spared
        if format >= 23
            @test abs(parts[1] + parts[2]) <= parts[4] <= 4096eps()
            @test energy.last_parallel_collision_magnetic_work == parts[2]
            @test energy.last_parallel_collision_residual == parts[1] + parts[2]
        end
        if format == 25
            r = st.pair.report[]
            channel = only(r.cross_population)
            changed = (count(moved[1:8]), count(moved[9:12]))
            @test channel.populations == (1, 2)
            @test 2 .* (channel.work.accepted, r.same_population.accepted) == changed
        end
    end
    # Rounding or a mean without a binary image refuses some of the drawn pairs.
    @test format == 16 || accepted > 0
    @test format < 18 || refused > 0

    fields, dt, _ = IN_FLIGHT
    st, species = model((; options..., fields...))
    step!(st, species, dt)
    check_transfer((; options..., fields...), format, st, species, dt)
end

const TEMPERATURES, DRIFTS = (8.0, 200.0, 4.0), (0.5, 0.0, -1.0)
const SPEED_CUTS, HEAT_CUTS = (-1.0, 0.5, 2.0), (0.5, 2.0)
const REFERENCE = (
    temperatures = TEMPERATURES,
    drifts = DRIFTS,
    parallel_edges = SPEED_CUTS,
    moment_edges = HEAT_CUTS,
)
const FREE = (; electromagnetic_free_energy = REFERENCE)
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
    ("no collisions", 28, (;), 2.0^-4),
    ("perpendicular exchange", 28, HEAT, 2.0^-4),
    ("equal rings", 29, FIXED, 2.0^-70),
    ("coupled rings", 29, COUPLED, 2.0^-4),
    ("channels", 29, (; COUPLED..., CHANNEL..., collision_rng = Xoshiro(2)), 2.0^-4),
]

@testset "The free energy follows the entropy with $(first(case))" for case in FREE_CASES
    _, format, options, dt = case
    st, species = model((; options..., FREE...))
    point = haskey(options, :electromagnetic_gyroaverage) ? POINT : (;)
    calm, twins = model((; point..., FREE...))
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
    if format == 29
        # The rings only exchange parallel velocities, and only after the motion.
        gain = entropy.(species, 1:3) - entropy.(twins, 1:3)
        @test collect(Float64.(closing.relative_entropy)) ≈ gain atol = 1e-12
        @test (mover.free_energy, opening.free_energy) == (free.free_energy, 0)
        @test (closing.parallel_kinetic, closing.magnetic) == (changes[1], changes[2])
        @test all(iszero, (closing.perpendicular_kinetic, closing.polarization, closing.electric))
    end
    check_transfer((; options..., FREE...), format, st, species, dt)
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
    @test (r.a, r.b, r.rounding) == (1, 0.5, energy(1, 0.5) - energy(0.25, 0.75))
    @test !iszero(r.rounding)
    # Here the rounded speeds would change the current, and there the result overflows.
    @test exchange(1.5, -2.5, big(1) // 3) === nothing
    @test exchange(floatmax(), -floatmax(), big(0) // 1) === nothing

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

@testset "A vector potential that cannot be solved or stored changes nothing" begin
    # In an extremely long box, the smallest eigenvalue vanishes beside the largest one. The
    # two populations cancel their charges.
    function distant(speed)
        species = [GyrocentreSet{Float64}(2; q, m = 1e20) for q in (1, -1)]
        for p in species
            p.X[1] .= (2e8, 1.7e9)
            p.mu .= 1e-20
        end
        species[1].vpar .= (speed, -speed)
        settings = (; B0, nring = 4, FIELDS..., COUPLED..., collision_rng = Xoshiro(1))
        return SlabGyrokineticPIC(FourierGrid(CELLS, (6e9, 2.0, 4.0)), species; settings...)
    end
    # A tracer drives no current, but its canonical velocity holds the potential times q/m.
    function tracer(q, m)
        st, species = build((;))
        push!(species, GyrocentreSet{Float64}(1; q, m))
        species[4].weight .= 0
        return SlabGyrokineticPIC(st.g, species; B0, nring = 4, FIELDS...)
    end
    function dense(charge, number; permeability = 0.5)
        st, species = build((;))
        species = map(species) do p
            weight = number .* p.weight
            return GyrocentreSet{Float64}(p.X, p.vpar, p.mu, weight, p.id, p.tag, charge * p.q, p.m)
        end
        return SlabGyrokineticPIC(st.g, species; B0, nring = 4, FIELDS..., permeability)
    end
    check_inputs(
        "gyrokinetic Ampère solve failed" => () -> init!(distant(1.0)),
        "vector potential is not finite" => () -> init!(dense(1, 1e3; permeability = 1e308)),
        "canonical parallel velocity is not finite" => () -> init!(tracer(1e10, 1e-300)),
        "lost the supplied mechanical velocity" => () -> init!(tracer(1, 1e-12)),
        "charge density is not representable" => () -> init!(dense(1e10, 1e300)),
    )
    # At rest there is no current, but no pair can find its common potential.
    st = init!(distant(0.0))
    drawn = sum(1:4) do _
        step!(st, st.owners, 2.0^-70)
        r = st.pair.report[]
        @test r.rejected_pairs == r.sampled_pairs
        return r.sampled_pairs
    end
    @test drawn > 0 && all(iszero, canonical(st))
end

# A state with changed entries of the collision receipt or of the record of the free energy.
function changed(s, part; changes...)
    old = s[part]
    values = [get(changes, name, getfield(old, name)) for name in fieldnames(typeof(old))]
    return (; s..., part => typeof(old)(values...))
end
receipt(s; changes...) = changed(s, :last_pair_collision; changes...)
record(s; changes...) = changed(s, :free_energy; changes...)
initial(s; changes...) = record(s; initial = merge(s.free_energy.initial, (; changes...)))
function channel(s, name; changes...)
    work = merge(getfield(s.last_pair_collision, name), (; changes...))
    return receipt(s; name => work)
end
# One unit of energy moves from the perpendicular to the parallel motion.
const ONE = big(1) // 1
exchanged(phase) =
    merge(phase, (; parallel = phase.parallel + ONE, perpendicular = phase.perpendicular - ONE))
function stage(s, name)
    latest = s.free_energy.latest
    return record(s; latest = merge(latest, (; name => exchanged(latest[name]))))
end
bump!(s, values) = (values[1][1] += 1; s)
unseeded(s) = (; s..., pair_opening = (; s.pair_opening..., rng = nothing))

@testset "A damaged checkpoint of an electromagnetic slab changes nothing" begin
    for (options, cases) in (
        HEAT => (
            "cannot contain source field work" => s -> receipt(s; field_energy_change = ONE),
            "requires typed coordinates, moments and RNG" => unseeded,
            "moments or marker counts differ" => s -> (s.pair_opening.mu[1][1] = -1; s),
            "outside the periodic chart" => s -> (s.pair_opening.X[1][1][1] = -1; s),
            "moments, work or RNG differ" => s -> bump!(s, s.pair_opening.mu),
        ),
        FIXED => (
            "nonzero field work or impulse" => s -> receipt(s; field_energy_change = ONE),
            "nonzero source work" => s -> receipt(s; kinetic_rounding = ONE),
            "lacks its canonical source rows" => unseeded,
            "canonical endpoints or RNG differ" => s -> bump!(s, s.pair_opening.canonical),
        ),
        (; FIXED..., WEIGHTED...) => (
            "ring pair checkpoint counts differ" => s -> receipt(s; sampled_pairs = 9),
            "pre-exchange potential differs" => s -> bump!(s, s.pair_opening.canonical),
        ),
        COUPLED => (
            "counts or work bounds differ" => s -> receipt(s; rejected_pairs = 9),
            "endpoint potential differs" => s -> bump!(s, s.pair_opening.canonical),
            "canonical endpoints or RNG differ" => s -> (; s..., pair_rng = Xoshiro(9)),
        ),
        (; COUPLED..., CHANNEL...) => (
            "order or populations differ" => s -> receipt(s; cross_population = ()),
            "counts or work differ" => s -> channel(s, :same_population; sampled = 9),
            "totals do not reconcile" => s -> channel(s, :total; energy_work_bound = ONE),
        ),
        FREE => (
            "history type differs" => s -> (; s..., free_energy = nothing),
            "phase is invalid" => s -> initial(s; parallel = -ONE),
            "entropy scaling differs" => s -> initial(s; particle_free_energy = ONE),
            "Hamiltonian history differs" => s -> initial(s; parallel = ONE),
            "differs from its initialized phase" => s -> stage(s, :before),
            "lacks finite opening" => s -> record(s; opening = nothing),
            "differs from fixed geometry" => s -> (s.free_energy.opening.mu[1][1] = -1; s),
            "changes fixed moments" => s -> bump!(s, s.free_energy.opening.mu),
            "stages differ from the replayed" => s -> stage(s, :before_closing),
        ),
        (; HEAT..., FREE...) =>
            ("pair replay operands differ" => s -> bump!(s, s.free_energy.opening.mu),),
        (; COUPLED..., FREE...) =>
            ("differs from its pre-exchange" => s -> bump!(s, s.pair_opening.canonical),),
    )
        run = model(options)
        fresh = H._checkpoint_state(run...)
        step!(run..., 2.0^-4)
        before, saved = state(run...), H._checkpoint_state(run...)
        damaged = Pair[message => change(deepcopy(saved)) for (message, change) in cases]
        # A state without a completed step cannot know the opening of a step.
        if haskey(options, :pair_collision_rate)
            opened = (; fresh..., pair_opening = saved.pair_opening)
            push!(damaged, "initial electromagnetic pair state has opening operands" => opened)
        else
            opened = record(fresh; opening = saved.free_energy.opening)
            push!(damaged, "history contains completed work" => opened)
        end
        for (message, s) in damaged
            @test_throws message H._restore_checkpoint_state!(run..., s)
            @test isempty(differences(state(run...), before))
        end
    end
end

@testset "A restart repeats coupled rings and their free energy" begin
    options = (; COUPLED..., CHANNEL..., FREE...)
    check_restart(() -> model(options), (st, species) -> step!(st, species, 2.0^-4))
end

@testset "The electromagnetic options name each unusable input" begin
    wrong(; options...) = build((; options...))
    function channels(list; pair_collision_rate = 0)
        return wrong(; COUPLED..., pair_collision_channels = list, pair_collision_rate)
    end
    link(populations, rate = 1.0) = (; populations, rate)
    free(; changes...) = wrong(; electromagnetic_free_energy = (; REFERENCE..., changes...))
    tiny = big"1e-400"
    check_inputs(
        "Ampère absolute tolerance must be finite" => () -> wrong(; ampere_atol = -1.0),
        "requires the electromagnetic slab" =>
            () -> wrong(; ampere_atol = 1.0, permeability = nothing),
        "permeability must be finite and positive" => () -> wrong(; permeability = 0.0),
        "positive represented Ampère tolerance" => () -> wrong(; ampere_atol = tiny),
        "positive represented Ampère tolerance" => () -> wrong(; field_rtol = 0, field_atol = 1),
        "must be an ordered tuple or vector" => () -> channels(1),
        "requires populations=(i,j) and rate" => () -> channels(((1, 2),)),
        "channel rate must be finite" => () -> channels((link((1, 2), -1.0),)),
        "channel rate underflowed" => () -> channels((link((1, 2), tiny),)),
        "must have disjoint populations" => () -> channels((link((1, 2)), link((2, 3)))),
        "same-population pair rate must be" =>
            () -> channels((link((1, 2)),); pair_collision_rate = -1.0),
        "same-population pair rate underflowed" =>
            () -> channels((link((1, 2)),); pair_collision_rate = tiny),
        "ring exchange probability" => () -> H._sg_ring_probability(Float64, 1e-200, 1e-200),
        "requires temperatures, parallel_edges" => () -> free(; edges = ()),
        "real temperatures in a tuple" => () -> free(; temperatures = 1.0),
        "one temperature and drift per population" => () -> free(; temperatures = (1.0, 1.0)),
        "reference temperature must be" => () -> free(; temperatures = (0.0, 1.0, 1.0)),
        "parallel drift must be finite" => () -> free(; drifts = (NaN, 0.0, 0.0)),
        "parallel cut must be finite" => () -> free(; parallel_edges = (Inf,)),
        "moment cut must be finite and positive" => () -> free(; moment_edges = (0.0,)),
        "must be strictly increasing" => () -> free(; parallel_edges = (1.0, 1.0)),
        "reference tail is out of range" => () -> free(; parallel_edges = (40.0,)),
        "unresolved bin mass" => () -> free(; moment_edges = (800.0,)),
    )
    # A law without a rate is no law.
    @test first(wrong(; COUPLED..., CROSS..., pair_collision_rate = 0)).pair === nothing
    @test first(channels((link((1, 2), 0.0),))).pair === nothing

    history(st) = st.electromagnetic.free.history
    function altered(st)
        h = history(st)[]
        budget = merge(h.latest, (; after = exchanged(h.latest.after)))
        history(st)[] = typeof(h)(h.initial, budget, h.opening)
    end
    for (message, options, change) in (
        ("pair source witness geometry", HEAT, st -> pop!(st.pair.opening.mu)),
        ("ring parallel source witness", FIXED, st -> pop!(st.pair.opening.canonical)),
        ("lacks its history", FREE, st -> history(st)[] = nothing),
        ("differs from its accepted endpoint", FREE, altered),
    )
        run = model(options)
        change(first(run))
        @test_throws message step!(run..., 0.25)
    end
end
