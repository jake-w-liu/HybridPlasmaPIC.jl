# The electrostatic model on an Apple GPU. A second program in double precision, exact laws of a
# single collision and conservation give the expected values.
using HybridPlasmaPIC, Test, Main.TestSupport
using Serialization: serialize
include("support/clouds.jl")
include("support/coulomb_history.jl")

const N, L, DT = 6, 3.0f0, 1 / 16
model_of(species; n = N, dt = DT, options...) =
    init!(metal_electrostatic_stepper((n,), (n * L / N,), map(resident, species); dt, options...))
diagnose(st) = metal_electrostatic_host_diagnostics(st)
snapshot(st) = metal_electrostatic_host_snapshot(st)

include("support/source_history.jl")
source_history((; settings...) -> model_of([ions(; q = -1), ions(; q = 1, m = 3)]; settings...))

energy(ps) = Q(ps.m) / 2 * sum(a -> sum(Q.(ps.weight) .* Q.(a) .^ 2), ps.v)
momentum(ps) = map(a -> Q(ps.m) * sum(Q.(ps.weight) .* Q.(a)), ps.v)

kick(shape, p, E) =
    merge(p, (; v = p.v .+ (p.q / p.m * DT / 2 * sum(faces(shape, p.x / (L / N), N) .* E), 0, 0)))

@testset "Motion in the field of the particles, $shape" for shape in (CIC(), TSC())
    # Some particles cross a node, a middle or the seam. The last population has no charge.
    species = [
        ions((0.05, (-2, 1, 0)), (1.7, (1.5, 0, -3)), (2.93, (3, 0, 0)); q = -1, weight = 3 / 4),
        ions((0.3, (0.5, 0, 0)), (1.45, (3, 1, 1)); q = 2, m = 4, weight = 1 / 2),
        ions((2.2, (-3.5, 0, 0)); q = 0),
        ions(; q = 1),
    ]
    st = model_of(species; shape, background_charge = 1 / 8)
    points = markers(species)
    rho, E = solve(shape, points, N, L / N, 1 / 8)
    @test error_of((Array(st.fields.rho), Array(st.fields.Ex)), (rho, E)) <= 1e-6
    for step = 1:4
        old, old_E = energy.(copy_particles_to_host.(st.species)), E
        @test step!(st) === st
        points = [kick(shape, p, E) for p in points]
        points = [merge(p, (; x = p.x + DT * p.v[1])) for p in points]
        rho, E = solve(shape, points, N, L / N, 1 / 8)
        points = [kick(shape, p, E) for p in points]
        check_markers(st.species, points, L)
        @test error_of((Array(st.fields.rho), Array(st.fields.Ex)), (rho, E)) <= 1e-5
        r = diagnose(st)
        @test (r.step, r.time) == (step, step * DT)
        particles = copy_particles_to_host.(st.species)
        @test r.kinetic_energy == sum(energy, particles)
        @test r.last_kinetic_change == sum(energy, particles) - sum(old)
        @test r.electric_energy ≈ L / N * sum(abs2, E) / 2 rtol = 1e-5
        for residual in (
            :last_charge_continuity_error,
            :projected_gauss_error,
            :last_projected_ampere_error,
            :last_field_work_residual,
        )
            @testset "$residual" begin
                @test abs(getproperty(r, residual)) <= 1e-5
            end
        end
        # The field gives up exactly the work of the averaged field. What remains between it and
        # the kinetic energy is the energy error of the step.
        field_change = L / N * (sum(abs2, E) - sum(abs2, old_E)) / 2
        change = r.last_kinetic_change + field_change
        @test abs(r.last_particle_work_residual - change) <= 1e-5
    end
    before = saved_state(st)
    step!(st; dt = 0)
    @test isempty(differences(before, saved_state(st)))
end

# Without charge, only the source changes the velocities.
@testset "A velocity bath" begin
    still, hot = (0.0, (1, -2, 1 / 2)), fill((1.0, (0, 0, 0)), 4096)
    cold = model_of(
        [ions(still; q = 0, m = 2), ions(still; q = 0)];
        velocity_bath = (frequency = (4, 0), temperature = 0, seed = 3),
    )
    foreach(_ -> step!(cold), 1:3)
    @test maximum(abs, only.(Array.(cold.species[1].v)) .- exp(-12DT) .* still[2]) <= 1e-6
    @test only.(Array.(cold.species[2].v)) == still[2]
    # A step moves no particle by half a cell, which takes nine standard deviations here.
    bath = model_of(
        [ions(hot; q = 0, m = 2, weight = 1 / 4)];
        velocity_bath = (frequency = 8, temperature = 3 / 8, seed = 3),
    )
    for steps in (1, 40)
        foreach(_ -> step!(bath), 1:steps)
        t = bath.step * DT
        # The mean of the squares of 12288 normal numbers has the relative deviation 0.013.
        variance = 3 / 16 * (1 - exp(-16t))
        v = map(Array, only(bath.species).v)
        @test sum(a -> sum(abs2, a), v) / (3 * 4096) ≈ variance rtol = 0.065
        for a in v
            @test abs(sum(a) / 4096) <= 5 * sqrt(variance / 4096)
        end
        for (a, b) in ((v[1], v[2]), (v[2], v[3]), (v[3], v[1]))
            @test abs(sum(a .* b) / 4096) <= 5 * variance / sqrt(4096)
        end
    end
    r, ps = diagnose(bath), copy_particles_to_host(only(bath.species))
    @test r.velocity_bath.last_exact_work == r.last_kinetic_change
    @test r.velocity_bath.total_work ≈ energy(ps) rtol = 1e-5
    @test collect(r.velocity_bath.total_momentum) ≈ collect(momentum(ps)) atol = 1e-2
end

@testset "Rounded cold drag cannot accumulate a transfer" for other_rate in (0, 1)
    still = (0.0, (1, -2, 1 / 2))
    species = [ions(still; q = 0, m = 2), ions(still; q = 0, weight = 0)]
    velocity_bath = (frequency = (2.0f0^-30, other_rate), temperature = 0, seed = 3)
    fresh() = step!(model_of(species; velocity_bath))
    function damage(s)
        source = s.velocity_bath
        phase = merge(source.phase, (previous_work = -1.0, total_work = -1.0))
        return merge(s, (velocity_bath = merge(source, (; phase)),))
    end
    message = iszero(other_rate) ? "inactive ledger" : "without active weight"
    check_restart(fresh, step!; refused = [message => damage])
end

# Each cell holds the same few particles, so that one step gives many independent collisions.
const CELLS = 1024
const SPEED = 2
filled(rows...; options...) =
    ions([((i - 1 / 2) * L / N, v) for i = 1:CELLS for v in rows]; q = 1 / 1024, options...)
const LEFT, RIGHT, SIDE = (-SPEED / 2, 0, 0), (SPEED / 2, 0, 0), (0, SPEED / 2, 0)
at_rate(rate; seed = 5, options...) =
    (; gcoeff = rate * SPEED^3 / DT, u_floor = 1 / 64, seed, options...)
velocities(ps) = [Float64.(row) for row in zip(map(Array, ps.v)...)]

@testset "Collision counts respect the bound species" begin
    cross = (species = (1, 2), gcoeff = 1, pairing = :reuse)
    species = [ions((x, (0, 0, 0)); q) for (q, x) in ((1, 0.25), (-1, 1.75))]
    st = model_of(species; coulomb = at_rate(1; cross))
    for _ = 1:2
        step!(st)
        source = st.coulomb
        check_coulomb_history(st, source.phase) do phase
            st.coulomb = typeof(source)(phase, source.populations, source.receipt, source.counts)
        end
    end
end

"The squared tangent of half the angle has the mean `rate`, with a tolerance of five deviations."
function check_angles(cosines, rate)
    if rate <= 1
        squares = (1 .- cosines) ./ (1 .+ cosines)
        @test sum(squares) / length(squares) ≈ rate rtol = 5 * sqrt(2 / length(squares))
    else
        @test abs(sum(cosines) / length(cosines)) <= 5 / sqrt(3 * length(cosines))
    end
end

@testset "Collisions between equal particles at the rate $rate" for rate in (1 / 100, 1000)
    st = model_of(
        [filled(LEFT, RIGHT; m = 2), filled(LEFT, RIGHT, SIDE)];
        n = CELLS,
        coulomb = at_rate(rate),
    )
    start = copy_particles_to_host.(st.species)
    step!(st)
    v = velocities(st.species[1])
    first_ones, others = v[1:2:end], v[2:2:end]
    check_angles([-a[1] / (SPEED / 2) for a in first_ones], rate)
    @test maximum(maximum(abs, a .+ b) for (a, b) in zip(first_ones, others)) <= 1e-5
    @test maximum(abs(sum(abs2, a) - 1) for a in v) <= 1e-5
    # An odd cell scatters three pairs in turn. This keeps the sums of the cell.
    v = velocities(st.species[2])
    for k in (1, 334, CELLS)
        three = v[3k-2:3k]
        @test maximum(abs, reduce(.+, three) .- SIDE) <= 1e-5
        @test sum(a -> sum(abs2, a), three) ≈ 3 rtol = 1e-5
        @test three[3] != SIDE
    end
    r = diagnose(st).coulomb_source
    @test (r.pair_events, r.triplets) == (4 * CELLS, CELLS)
    stop = copy_particles_to_host.(st.species)
    @test r.last_exact_work == sum(energy, stop) - sum(energy, start)
end

@testset "Collisions between species, pairing = $pairing" for pairing in (:matched, :reuse)
    rate = 1 / 100
    cross = (; species = (1, 2), gcoeff = rate * SPEED^3 / DT, pairing)
    species = [filled(LEFT; m = 1), filled(RIGHT; m = 3)]
    st = model_of(species; n = CELLS, coulomb = (; at_rate(0)..., cross))
    step!(st)
    a, b = map(velocities, st.species)
    relative = [y .- x for (x, y) in zip(a, b)]
    check_angles([u[1] / SPEED for u in relative], rate)
    @test maximum(abs(sum(abs2, u) - SPEED^2) for u in relative) <= 1e-5
    @test maximum(maximum(abs, x .+ 3 .* y .- (SPEED, 0, 0)) for (x, y) in zip(a, b)) <= 1e-5
    r = diagnose(st).coulomb_source
    @test (r.pair_events, r.cross.pair_events) == (0, CELLS)
    # Only repeated use lets the third particle of a cell take part.
    crowded = [filled(LEFT; m = 1), filled(RIGHT, SIDE; m = 3)]
    st = model_of(crowded; n = CELLS, coulomb = (; at_rate(0)..., cross))
    step!(st)
    @test diagnose(st).coulomb_source.cross.pair_events == (pairing == :reuse ? 2 : 1) * CELLS
    totals(s) = (sum(energy, s), sum(collect ∘ momentum, s))
    before, after = totals(crowded), totals(copy_particles_to_host.(st.species))
    @test after[1] ≈ before[1] rtol = 1e-5
    @test after[2] ≈ before[2] rtol = 1e-5
end

@testset "A heavy particle recoils with the ratio of the weights" begin
    ps = filled(LEFT, RIGHT)
    ps.weight[2:2:end] .= 4
    st = model_of([ps]; n = CELLS, coulomb = (; at_rate(1 / 100)..., weight_policy = :stochastic))
    step!(st)
    v = velocities(only(st.species))
    @test all(!=(LEFT), v[1:2:end])
    @test count(!=(RIGHT), v[2:2:end]) / CELLS ≈ 1 / 4 atol = 5 * sqrt(3 / 16 / CELLS)
end

const PAIR = (rate = 40, capacity = 6, weight = 1 / 2, seed = 7, velocity = (1, -2, 0), tag = 9)
@testset "A supply of pairs, $shape" for shape in (CIC(), TSC())
    seeds = [ions((0.3, (0, 0, 0)); q = -1, first_id = 4), ions(; q = 1, m = 3)]
    st = model_of(seeds; shape, pair_supply = PAIR)
    E = last(solve(shape, markers(seeds), N, L / N))
    # Forty pairs per unit of time give 2, 5 and 7 pairs after three steps. Six are left.
    for total in (2, 5, 6, 6)
        old, old_E = sum(energy, copy_particles_to_host.(st.species)), E
        step!(st)
        a, b = copy_particles_to_host.(st.species)
        @test (nparticles(a), nparticles(b)) == (1 + total, total)
        @test sort([a.id[2:end]; b.id]) == 5:4+2total
        @test all(==(9), [a.tag[2:end]; b.tag])
        @test all(==(1 // 2), [a.weight[2:end]; b.weight])
        source = diagnose(st).pair_supply
        @test (source.born, source.remaining) == (total, 6 - total)
        fresh = source.last_born
        @test last(a.x[1], fresh) == last(b.x[1], fresh)
        for ps in (a, b), c = 1:3
            @test all(==(PAIR.velocity[c]), last(ps.v[c], fresh))
        end
        expected = markers((a, b))
        rho, E = solve(shape, expected, N, L / N)
        @test error_of((Array(st.fields.rho), Array(st.fields.Ex)), (rho, E)) <= 1e-5
        # A new pair has the kinetic energy 5 and no net charge. The other energies change only
        # by the energy error of the step.
        kinetic_change = sum(energy, (a, b)) - old - 5fresh
        field_change = L / N * (sum(abs2, E) - sum(abs2, old_E)) / 2
        residual = diagnose(st).last_particle_work_residual
        @test abs(residual - kinetic_change - field_change) <= 1e-5
    end
    late = model_of(seeds; pair_supply = (; PAIR..., birth_limit = 2))
    step!(late)
    check_rejected(() -> step!(late), "birth limit", late)
end

@testset "Photoionization of neutral particles" begin
    count, hazard = 4096, 8
    st = model_of(
        [ions(; q = -1), ions(; q = 1, m = 3)];
        photoionization = (;
            hazard,
            capacity = count,
            weight = 1 / 4096,
            photon_energy = 5 / 2,
            binding_energy = 1,
            seed = 7,
            tag = 2,
        ),
    )
    for step = 1:3
        step!(st)
        source = diagnose(st).photoionization
        fraction = 1 - exp(-hazard * step * DT)
        @test source.born / count ≈ fraction atol = 5 * sqrt(fraction * (1 - fraction) / count)
        @test source.born + source.remaining == count
        a, b = copy_particles_to_host.(st.species)
        @test allunique([a.id; b.id])
        # The products leave in opposite directions along one of the axes with the excess energy.
        rows = nparticles(a)+1-source.last_born:nparticles(a)
        u, w = map(ps -> [ntuple(d -> ps.v[d][p], 3) for p in rows], (a, b))
        @test a.x[1][rows] == b.x[1][rows]
        @test maximum(maximum(abs, x .+ 3 .* y) for (x, y) in zip(u, w)) <= 1e-6
        @test all(x -> sum(!iszero, x) == 1, u)
        @test all(((x, y),) -> isapprox(sum(abs2, x) + 3sum(abs2, y), 3; rtol = 1e-6), zip(u, w))
        for axis = 1:3, sign in (1, -1)
            share = sum(x -> sign * x[axis] > 0, u) / length(u)
            @test share ≈ 1 / 6 atol = 5 * sqrt(5 / 36 / length(u))
        end
    end
end

# Two particles at most reach each node, so that the order of the sums does not matter.
const SPARSE = [
    ions((0.3, (1, 0, 1)), (1.8, (-1, 1, 0)); q = -1),
    ions((0.31, (0, 1, 0)), (1.81, (1, 0, 0)); q = 1, m = 3, first_id = 3),
]
const NEUTRAL = [ions([(0.3, (v, 1, -v)) for v = 1:3]; q = 0)]
const PHOTONS = (hazard = 8, capacity = 2, weight = 1 / 2, photon_energy = 2, binding_energy = 1)
const CROSS = (species = (1, 2), gcoeff = 1)
const DAMAGES = [
    "family, schema or phase" => saved -> (; saved..., schema = 2),
    "record inventory differs" => saved -> Base.structdiff(saved, (; phase = 0)),
    "configuration differs" => saved -> (; saved..., configuration = (; n = (N,))),
    "time differs from its fixed step history" => saved -> (; saved..., time = 1.0f0),
    "exceed native range" => saved -> (; saved..., last_impulse = saved.last_impulse .* Inf32),
    "population order differs" => saved -> (; saved..., species = []),
    "restored state" =>
        saved -> (; saved..., fields = (; saved.fields..., Ex = -saved.fields.Ex)),
]
const RUNS = (
    plain = (SPARSE[1:1], (;)),
    quadratic = (SPARSE[1:1], (; shape = TSC())),
    bath = (SPARSE[1:1], (; velocity_bath = (frequency = 1, temperature = 2, seed = 4))),
    collisions = (NEUTRAL, (; coulomb = at_rate(1))),
    random_collisions = (NEUTRAL, (; coulomb = at_rate(1; weight_policy = :stochastic))),
    cross = (SPARSE, (; coulomb = at_rate(0; cross = CROSS))),
    reuse = (SPARSE, (; coulomb = at_rate(0; cross = (; CROSS..., pairing = :reuse)))),
    supply = ([ions(; q = -1), ions(; q = 1, m = 3)], (; pair_supply = (; PAIR..., rate = 16))),
    photons = ([ions(; q = -1), ions(; q = 1, m = 3)], (; photoionization = PHOTONS)),
)
@testset "Restart, $name" for (name, (species, options)) in pairs(RUNS)
    refused = name == :plain ? DAMAGES : Pair[]
    check_restart(() -> model_of(species; options...), step!; refused)
end

@testset "Refused configurations" begin
    build(species = SPARSE; options...) = () -> model_of(species; options...)
    bath(; options...) =
        build(velocity_bath = (; frequency = 1, temperature = 1, seed = 1, options...))
    collide(; options...) = build(coulomb = (; gcoeff = 1, u_floor = 1, seed = 1, options...))
    supply(; options...) = build(pair_supply = (; PAIR..., options...))
    uneven = [ions((0.3, (0, 0, 0)), (0.4, (0, 0, 0)))]
    uneven[1].weight[2] = 2
    check_inputs(
        "needs one integer count" =>
            () -> metal_electrostatic_stepper((4.0,), (L,), map(resident, SPARSE); dt = DT),
        "array of private populations" =>
            () -> metal_electrostatic_stepper((N,), (L,), SPARSE; dt = DT),
        "array of private populations" => build([]),
        "grid exceeds" => build(n = 1),
        "supports CIC() or TSC()" => build(shape = NGP()),
        "requires positive fixed dt" => build(dt = 0),
        "dt must be finite and nonnegative" => build(dt = -DT),
        "fixed charge must be zero or normal" => build(background_charge = 1e-40),
        "half kick exceeds native range" => build([ions(; q = 2e-38)]),
        "seed exceeds the native particle" => build([ions((-0.1, (0, 0, 0)))]),
        "seed exceeds the native particle" => build(uneven; coulomb = at_rate(1)),
        "accepts one particle or velocity source" =>
            build(pair_supply = PAIR, coulomb = at_rate(1)),
        "requires frequency, temperature and seed" => build(velocity_bath = (; seed = 1)),
        "needs one frequency per species" => bath(frequency = (1, 1, 1)),
        "frequency must be nonnegative" => bath(frequency = -1),
        "temperature must be nonnegative" => bath(temperature = -1),
        "seed must be an integer" => bath(seed = 1.0),
        "bath attenuation must be" => bath(frequency = 1e4),
        "requires gcoeff, u_floor and seed" => build(coulomb = (; seed = 1)),
        "weight_policy must be" => collide(weight_policy = :other),
        "speed floor must be positive" => collide(u_floor = 0),
        "needs one coefficient per population" => collide(gcoeff = (1,)),
        "gcoeff must be real and nonnegative" => collide(gcoeff = -1),
        "requires species and gcoeff" => collide(cross = (; gcoeff = 1)),
        "pairing must be" => collide(cross = (; CROSS..., pairing = :other)),
        "two ascending species" => collide(cross = (; CROSS..., species = (2, 1))),
        "gcoeff must be positive" => collide(cross = (; CROSS..., gcoeff = 0)),
        "two nonzero charges" =>
            build([SPARSE[1], NEUTRAL[1]]; coulomb = at_rate(1; cross = CROSS)),
        "requires rate, capacity and weight" => build(pair_supply = (; rate = 1)),
        "negative/positive order" => build(reverse(SPARSE); pair_supply = PAIR),
        "weight positive" => supply(weight = 0),
        "three velocity components" => supply(velocity = 1),
        "requires hazard, capacity" => build(photoionization = (; hazard = 1)),
        "at or above the positive binding" =>
            build(photoionization = (; PHOTONS..., photon_energy = 1 / 2)),
    )
    same = resident(SPARSE[1])
    @test_throws "storage roles overlap" init!(
        metal_electrostatic_stepper((N,), (L,), [same, same]; dt = DT),
    )
end

@testset "Fixed steps accumulate the represented Float32 duration" begin
    dt = 0.1f0
    st = model_of([ions((0.1, (0.5, 0, 0)); q = 0)]; dt)
    foreach(_ -> step!(st), 1:7)
    saved = snapshot(st)
    @test saved.time == foldl(+, fill(dt, 7); init = 0.0f0) != 7dt
    st.time = 7dt
    @test_throws "fixed step history" step!(st; dt = 0)
    @test_throws "fixed step history" step!(st)
    @test (st.step, st.time) == (7, 7dt)
    st.time = saved.time
    @test isequal(snapshot(st), saved)
    @test snapshot(step!(st)).step == 8
end

@testset "A refused step changes nothing" begin
    fresh = metal_electrostatic_stepper((N,), (L,), map(resident, SPARSE); dt = DT)
    @test_throws "requires an initialized" step!(fresh)
    st = model_of([ions((0.1, (4.1, 0, 0)); q = 0)])
    check_rejected(() -> step!(st), "drift, deposition", st)
    check_rejected(() -> step!(st; dt = 2DT), "requires its fixed timestep", st)
    weight = only(st.species).weight
    only(st.species).weight = copy(weight)
    @test_throws "call init! explicitly" step!(st)
    only(st.species).weight = weight
    # A new start sets the clock back and counts the starts of a random source.
    bath = model_of(SPARSE; velocity_bath = (frequency = 1, temperature = 1, seed = 1))
    step!(bath)
    init!(bath)
    s = snapshot(bath)
    @test (s.time, s.step, s.velocity_bath.phase.epoch) == (0, 0, 1)
end
