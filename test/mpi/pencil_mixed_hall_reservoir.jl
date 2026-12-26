# Ions that enter and leave the open Hall model through its walls, on 4 ranks. Without a field each
# ion flies straight, so its history follows from the documented law of the random numbers.
using HybridPlasmaPIC, Test, Main.TestSupport
include("../support/pencil_fields.jl")
include("../support/pencil_particles.jl")
include("../support/pencil_mixed_hall.jl")
include("../models/support/saved_states.jl")
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
const Q = Rational{BigInt}
const SEED = 20261222

const CLOSED = OpenHallReservoir(1.0, -1.0, 0.0) # Its ions move away from the plasma.
const WARM = OpenHallReservoir(
    0.5,
    2.0,
    0.5;
    tangent_drift = (1.0, -0.5),
    tangent_spread = (0.3, 0.2),
    weight = 1 / 8,
    tag = UInt32(3),
)
const HOT = OpenHallReservoir(0.2, 3.0, 1.0; tangent_spread = (0.5, 0.25), weight = 1 / 8)
# In one step of 1/8 these ions can cross the box, and in the second case also return.
const FAST = OpenHallReservoir(0.06, 30.0, 0.0; weight = 1 / 4, tag = UInt32(4))
const FASTER = OpenHallReservoir(0.05, 50.0, 0.0; weight = 1 / 4)

# In each step a source is active from one time to another, and so many times as strong. The guide
# explains the numbers of the checkpoint formats.
const ALWAYS = ((0, 1 // 8, 1), (1 // 8, 1 // 4, 1))
const PULSED = ((0, 1 // 16, 1), (1 // 8, 1 // 4, 2))
const LATE = ((0, 0, 0), (1 // 8, 1 // 4, 1))
const CASES = (
    absorbing = (
        schema = 17,
        sources = ((WARM, FAST), (CLOSED, HOT)),
        active = (ALWAYS, ALWAYS, ALWAYS, PULSED),
        options = (
            source_flux_profiles = (
                (nothing, nothing),
                (nothing, (times = (0, 1 // 16, 1 / 8, 1), multipliers = [1, 0, 2])),
            ),
        ),
    ),
    reflecting = (
        schema = 1041,
        sources = ((FASTER, CLOSED), (CLOSED, CLOSED)),
        active = (LATE, ALWAYS, ALWAYS, ALWAYS),
        options = (
            ion_boundary = (:absorbing, :specular),
            source_flux_profiles = (
                ((times = [1 / 8, 1], multipliers = (1,)), nothing),
                (nothing, nothing),
            ),
        ),
    ),
)

"Return a model without a magnetic field and without electron pressure."
function free((; sources, options); ions = bounded_plasma(BOX), others...)
    op = distributed_mixed_shock_operators(BOX...)
    return distributed_mixed_hall_pic(
        op,
        HybridModel(IsothermalElectrons(0.0); nfloor = FLOOR),
        share(ions),
        ntuple(_ -> distributed_field(op), 3);
        sources,
        reservoir_seed = SEED,
        namespaces = (0, 7),
        sat_speeds = (0.0, 0.0), # There is no field, and the sources are very fast.
        options...,
        others...,
    )
end

"Return a new ion, the random number for its age and how many random numbers it has used."
function newborn(source, face, id)
    seed = H._combine_seed(H._combine_seed(UInt64(SEED), 0x4850494342495254), id)
    rng = H._ReservoirDrawView(Xoshiro(seed), typemax(Int), 0)
    speed, u = flux_speed(rng, source.drift, source.spread), rand(rng, Float64)
    place = (3.5 * rand(rng, Float64), 2.0 * rand(rng, Float64))
    normal = (randn(rng, Float64), randn(rng, Float64))
    tangent = source.tangent_drift .+ source.tangent_spread .* normal
    x, v = face == 1 ? (0.0, speed) : (2.4, -speed)
    ion = (; id, x = (x, place...), v = (v, tangent...), source.weight, source.tag)
    return ion, u, rng.used
end

"""
    fly(ion, time, mirror)

Return the ion after a free flight, the wall through which it has left, or 0, and whether the
upper wall, which can be a mirror, has reflected it.
"""
function fly(ion, time, mirror)
    (x, y, z), v, top = Q.(ion.x) .+ Q.(ion.v) .* time, ion.v, Q(2.4)
    reflected = mirror && x >= top
    reflected && ((x, v) = (2top - x, (-v[1], v[2], v[3])))
    wall = x <= 0 ? 1 : x >= top ? 2 : 0
    place = Float64.((x, mod(y, Q(3.5)), mod(z, Q(2.0))))
    return (; ion..., x = place, v), wall, reflected
end

"Return the number, mass, charge, momentum and kinetic energy of an ion."
function inventory(ps, ion)
    mass, v = Q(ps.m) * Q(ion.weight), Q.(ion.v)
    return [1, mass, Q(ps.q) * Q(ion.weight), (mass .* v)..., mass * sum(abs2, v) / 2]
end
table(rows) = reduce(hcat, [[r.count, r.mass, r.charge, r.momentum..., r.kinetic] for r in rows])

"Put ions into a particle set like `ps`."
function gathered(ps, ions)
    set = ParticleSet{3,Float64}(length(ions); ps.q, ps.m)
    for (p, ion) in enumerate(ions)
        setindex!.(set.x, ion.x, p)
        setindex!.(set.v, ion.v, p)
        set.weight[p], set.id[p], set.tag[p] = ion.weight, ion.id, ion.tag
    end
    return set
end

"""
    history(case)

Return for both steps the ions, the sums over those that enter and leave, with one column for each
wall of each species, the contacts with the mirror and the momentum that it takes up, the use of
random numbers and the state of the sources.
"""
function history((; sources, active, options))
    mirror, species = haskey(options, :ion_boundary), bounded_plasma(BOX)
    ions = map(species) do ps
        map(1:nparticles(ps)) do p
            x, v = getindex.(ps.x, p), getindex.(ps.v, p)
            (; id = ps.id[p], x, v, weight = ps.weight[p], tag = ps.tag[p])
        end
    end
    carry, opening = zeros(Q, 4), map(ps -> nparticles(ps) + 1, species)
    next = copy(opening)
    return map(1:2) do k
        born, exits, hits = zeros(Q, 7, 4), zeros(Q, 7, 4), zeros(Q, 2, 4)
        old, draws = sum(length, ions), 0
        for (s, ps) in enumerate(species)
            flights = Tuple{Any,Q}[(ion, 1 // 8) for ion in ions[s]]
            for (face, source) in enumerate(sources[s])
                slot = 2s - 2 + face
                start, stop, gain = active[slot][k]
                # Each wall has the area 3.5 x 2 = 7.
                flux = Q(source.density) * Q(flux_per_density(source.drift, source.spread))
                amount = carry[slot] + flux * 7 / Q(source.weight) * gain * (stop - start)
                births = floor(Int, amount)
                carry[slot] = amount - births
                for _ = 1:births
                    id = global_particle_id(next[s]; species = (0, 7)[s])
                    ion, u, used = newborn(source, face, id)
                    born[:, slot] += inventory(ps, ion)
                    push!(flights, (ion, k // 8 - start - (1 - Q(u)) * (stop - start)))
                    next[s], draws = next[s] + 1, draws + used
                end
            end
            ions[s] = empty(ions[s])
            for (ion, time) in flights
                moved, wall, reflected = fly(ion, time, mirror)
                momentum = Q(ps.m) * Q(ion.weight) * abs(Q(ion.v[1]))
                reflected && (hits[:, 2s] += [1, 2momentum])
                wall == 0 ? push!(ions[s], moved) : (exits[:, 2s-2+wall] += inventory(ps, moved))
            end
        end
        phase = (
            alpha = Tuple(carry),
            next_index = Tuple(next),
            initial_next_index = Tuple(opening),
            elapsed = k // 8,
        )
        (; particles = map(gathered, species, ions), born, exits, hits, old, draws, phase)
    end
end

"Return the smallest limits that allow these steps."
function needs(steps)
    births = map(k -> Int(sum(k.born[1, :])), steps)
    return (
        max_births = maximum(births),
        max_particles = maximum(map((k, new) -> k.old + new, steps, births)),
        max_draws = maximum(k -> k.draws, steps),
    )
end

@testset "Ions follow the law of the sources between $name walls" for name in keys(CASES)
    steps = history(CASES[name])
    sim = free(CASES[name]; needs(steps)...)
    @test EXT._mixed_pic_checkpoint_config(sim).schema == CASES[name].schema
    for expected in steps
        @test step!(sim, 1 / 8) === sim
        state = mixed_hall_pic_state(sim)
        report = state.report
        @test maximum(abs, table(report.born) - expected.born) == 0
        @test maximum(abs, table(report.exits) - expected.exits) == 0
        @test report.ion_energy_injected == sum(expected.born[7, :])
        @test report.reservoir_draws == expected.draws
        @test state.reservoir_phase == expected.phase
        @test particle_error(state.species, expected.particles) <= 4eps()
        name == :reflecting || continue
        hits = reduce(hcat, [[wall.contacts, wall.normal_impulse] for wall in report.ion_wall])
        @test maximum(abs, hits - expected.hits) == 0
    end
end

@testset "A restart continues the sources" begin
    fresh() = free(CASES.absorbing; needs(history(CASES.absorbing))...)
    advance!(sim) = step!(sim, 1 / 8)
    late(record) = merge(record, (; phase = merge(record.phase, (; time = 2record.phase.time))))
    check_restart(fresh, advance!; refused_manifests = ["first-step duration differs" => late])
    check_manifest(advance!(advance!(fresh())), "differs from its represented clock" => late)
    # The first step has no births. The next has reflections and same-step escapes.
    reflecting() = free(CASES.reflecting; needs(history(CASES.reflecting))...)
    check_restart(reflecting, advance!)
end

@testset "Replay includes the impulse from newborns that leave in the same step" begin
    # Even the last newborn travels at least 50 * 7/64, more than twice the box length.
    pulse = (times = (0, 1 // 64, 1 // 8, 9 // 64), multipliers = (8, 0, 8))
    ions = bounded_plasma(BOX)
    for ps in ions, v in ps.v
        fill!(v, 0)
    end
    sim = free(
        CASES.reflecting;
        ions,
        source_flux_profiles = ((pulse, nothing), (nothing, nothing)),
        max_births = 9, # The first pulse reserves 8 markers and the second 9.
        max_particles = typemax(Int),
        max_draws = typemax(Int),
    )
    step!(sim, 1 / 8)
    report = mixed_hall_pic_state(sim).report
    @test report.ion_wall[2].contacts == report.born[1].count > 0
    @test report.exits[1].count == report.born[1].count
    # Cancel the wall impulse and compensate in the kick to preserve the total momentum.
    function cancel_wall(record)
        impulse = record.phase.report.ion_wall[2].normal_impulse
        changed = put(zero, :phase, :report, :ion_wall, 2, :normal_impulse)(record)
        return put(p -> p - impulse, :phase, :report, :kick_momentum, 1)(changed)
    end
    check_manifest(sim, "wall contact receipt has invalid impulse" => cancel_wall)
    step!(sim, 1 / 8)
    step!(sim, 1 / 8)
    # Both pulses are now in the past. They cannot fit into a single earlier step, and
    # the exact clock cannot move by one subnormal tick when every half step is normal.
    tick = Q(nextfloat(0.0))
    check_manifest(
        sim,
        "earlier birth count exceeds" => put(lower, :phase, :step),
        "differs from its represented clock" =>
            put(x -> x + tick, :phase, :reservoir_phase, :elapsed),
    )
end

const ENOUGH = needs(history(CASES.absorbing)[1:1])

@testset "Identical birth reservations cannot mix different source policies" begin
    # Each simulation is valid on its own. Only rank 1 steps the other one.
    build(; options...) = free(CASES.absorbing; ENOUGH..., max_draws = typemax(Int), options...)
    original = build()
    for other in (build(; reservoir_seed = SEED + 1), build(; max_draws = ENOUGH.max_draws))
        mixed = faulty(other, original)
        held = contents(mixed_hall_pic_state(mixed))
        @test_throws on_rank(1, "reservoirs configuration differs") step!(mixed, 1 / 8)
        @test isempty(differences(contents(mixed_hall_pic_state(mixed)), held))
    end
    @test step!(original, 1 / 8) === original
end

@testset "Steps that need more than their limits" begin
    for (limit, message) in (
        :max_births => "births exceed max_births",
        :max_particles => "exceeds max_particles before exits",
        :max_draws => "budget exhausted",
    )
        sim = free(CASES.absorbing; ENOUGH..., limit => ENOUGH[limit] - 1)
        before = contents(mixed_hall_pic_state(sim))
        @test_throws message step!(sim, 1 / 8)
        @test isempty(differences(contents(mixed_hall_pic_state(sim)), before))
    end
    # By default the first species has the numbers of family 0 and the second those of family 1.
    # After the largest number of a family, no other is left for a new ion.
    ions = bounded_plasma(BOX)
    ions[1].id[1] = global_particle_id(2^48 - 1)
    assign_global_particle_ids!(ions[2]; species = 1)
    sim = free(CASES.absorbing; ions, namespaces = nothing, ENOUGH...)
    @test_throws "exhausted a species namespace" step!(sim, 1 / 8)
end

@testset "Sources that are refused" begin
    refused(; others...) = () -> free(CASES.absorbing; ENOUGH..., others...)
    electrons, repeated = bounded_plasma(BOX), bounded_plasma(BOX)
    electrons[1].q = -1
    repeated[2].id[2] = repeated[2].id[1]
    profile(high) = refused(source_flux_profiles = ((nothing, high), (nothing, nothing)))
    pulse(times, multipliers) = profile((; times, multipliers))
    check_inputs(
        "controls require sources" => refused(sources = nothing),
        "at least one ion species" => refused(ions = empty(electrons)),
        "positive grid-precision ion charges" => refused(ions = electrons),
        "two grid-precision sources per species" => refused(sources = ((WARM, FAST),)),
        "two grid-precision sources per species" => refused(sources = (WARM, FAST)),
        "nonnegative UInt64-sized seed" => refused(reservoir_seed = 1.0),
        "reservoir_seed must be nonnegative" => refused(reservoir_seed = -1),
        on_rank(1, "reservoirs configuration differs") => refused(reservoir_seed = faulty(1, 2)),
        "one integer namespace per species" => refused(namespaces = (0,)),
        "one integer namespace per species" => refused(namespaces = (0.0, 7.0)),
        "namespaces must be distinct" => refused(namespaces = (7, 7)),
        "requires zero injector rate" => refused(ion_boundary = (:specular, :absorbing)),
        "max_births must be a nonnegative" => refused(max_births = -1),
        "max_particles must be a nonnegative" => refused(max_particles = nothing),
        "max_draws must be a nonnegative" => refused(max_draws = 1.0),
        "two face entries per species" => refused(source_flux_profiles = (nothing, nothing)),
        "requires times and multipliers" => profile((; times = (0, 1))),
        "one multiplier per knot interval" => pulse((0, 1, 2), (1,)),
        "times must be finite and nonnegative" => pulse((-1, 1), (1,)),
        "multipliers must be finite and nonnegative" => pulse((0, 1), (Inf,)),
        "times must strictly increase" => pulse((1, 1), (1,)),
        "outside its species namespace" => refused(namespaces = (0, 1)),
        "rank already exceeds max_particles" => refused(max_particles = 1),
        "global count exceeds max_particles" => refused(max_particles = 399),
        "unique" => refused(ions = repeated),
    )
end
