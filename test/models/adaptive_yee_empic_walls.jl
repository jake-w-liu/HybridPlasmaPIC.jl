# Particles that meet the conducting walls of an adaptive Yee mesh. Walls that remove or launch
# particles are tested in adaptive_yee_empic_open.jl.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/adaptive_yee_empic.jl")

const OPEN, UNIT = (nothing, nothing), (1, 1)
const REST = ((0, 0, 0), (0, 0, 0))
bouncy(coefficient; options...) = (; law = :restitution, coefficient, options...)
warm(temperature) = (; law = :thermal, temperature)

# Neutral particles feel no field, so that their paths have a closed form. Mass times weight is
# one. The first path crosses the box almost three times in one step.
const LONG = ((3 / 2, 1 / 2, 5 / 4), (512, 16, -8))
const DIAGONAL_WAY = ((2, 1, 5 / 4), (128, 64, 40))
const LOSSY = (x = 15 / 16, y = 3 / 4, z = 9 / 8)
const BOUNCES = (
    specular = (
        options = (particle_boundary = :specular,),
        start = LONG,
        finish = ((5 / 2, 3 / 4, 9 / 8), (-512, 16, -8)),
        times = [3 // 16, 9 // 16, 15 // 16],
        impulse = ((-1024, 2048), (0, 0), (0, 0)),
    ),
    restitution = (
        options = (
            particle_boundary = :restitution,
            normal_restitution = ((1 // 2, 3 // 4), UNIT, UNIT),
        ),
        start = LONG,
        finish = (Tuple(LOSSY), (192, 16, -8)),
        times = [3 // 16, 11 // 16],
        impulse = ((-576, 896), (0, 0), (0, 0)),
    ),
    mixed = (
        options = (
            particle_boundary = :mixed,
            wall_laws = ((bouncy(1 // 2), bouncy(3 // 4)), OPEN, OPEN),
        ),
        start = LONG,
        finish = (Tuple(LOSSY), (192, 16, -8)),
        times = [3 // 16, 11 // 16],
        impulse = ((-576, 896), (0, 0), (0, 0)),
    ),
    # A rough wall takes the tangential velocity halfway to its own.
    rough = (
        options = (
            particle_boundary = :mixed,
            wall_laws = ((:specular, bouncy(3 // 4; tangential = 1 // 2)), OPEN, OPEN),
            wall_velocity = (((0, 0, 0), (0, 32, -16)), REST, REST),
        ),
        start = LONG,
        finish = ((15 / 8, 109 / 128, 275 / 256), (384, 24, -12)),
        times = [3 // 16, 11 // 16],
        impulse = ((-768, 896), (0, 0), (0, 0)),
        driven = -8 * 32 - 4 * 16,
    ),
    corner = (
        options = (particle_boundary = :specular, periodic = EDGES),
        start = DIAGONAL_WAY,
        finish = ((2, 1, 15 / 8), (-128, -64, 40)),
        times = [1 // 2],
        impulse = ((0, 256), (0, 128), (0, 0)),
    ),
    # Both walls drag the particle along the edge between them, with the weights 1/6 and 1/2.
    rough_corner = (
        options = (
            particle_boundary = :mixed,
            periodic = EDGES,
            wall_laws = (
                (:specular, bouncy(1; tangential = 1 // 2)),
                (:specular, bouncy(1 // 2; tangential = 0)),
                OPEN,
            ),
            wall_velocity = (((0, 0, 0), (0, 0, -20)), ((0, 0, 0), (0, 0, 15)), REST),
        ),
        start = DIAGONAL_WAY,
        finish = ((2, 5 / 4, 213 / 128), (-128, -32, 13)),
        times = [1 // 2],
        impulse = ((0, 256), (0, 96), (0, 0)),
        # Each wall takes 2*weight*(mean velocity of the particle - wall velocity).
        driven = 1 // 3 * (53 // 2 + 20) * -20 + (53 // 2 - 15) * 15,
    ),
)
bounce(case; options...) = empic([swarm(case.start; q = 0, m = 2)]; case.options..., options...)

@testset "The exact path of a neutral particle, $name" for (name, case) in pairs(BOUNCES)
    faces = haskey(case.options, :periodic) ? 2 : 1
    contacts = faces * length(case.times)
    for options in ((;), (multirate_dt = STEP, refinements = INNER))
        model = bounce(case; options..., max_wall_contacts = contacts)
        step!(model, STEP)
        ps, r = only(adaptive_yee_particles(model)), diagnose(model)
        @test (only.(ps.x), only.(ps.v)) == case.finish
        times = if haskey(options, :multirate_dt)
            count = length(r.last_wall_intervals)
            @test count == r.finest_step == 2
            [(k - 1 + e.parameter) / count for k = 1:count for e in r.last_wall_intervals[k].events]
        else
            [e.parameter for e in r.wall_events]
        end
        @test times == case.times
        @test r.wall_contact_count == contacts
        @test r.wall_impulse == case.impulse
        speed(v) = sum(abs2, Q.(v)) / 2
        @test r.wall_work == speed(case.finish[2]) - speed(case.start[2])
        @test r.last_kinetic_change == r.wall_work
        haskey(case, :driven) || continue
        @test r.wall_mechanical_energy == case.driven
        @test r.wall_heat == -r.wall_work - case.driven
        lost = Q.(case.start[2]) .- case.finish[2]
        if name == :rough
            @test r.wall_vector_impulse[1][2] == (896, -8, 4)
        else
            @test reduce(.+, Iterators.flatten(r.wall_vector_impulse)) == lost
        end
    end
    tight = bounce(case; max_wall_contacts = contacts - 1)
    check_rejected(() -> step!(tight, STEP), "exceeds its PEC wall contact budget", tight)
end

@testset "Limits of a path" begin
    # A wall that keeps the normal velocity holds the particle also in later steps.
    sticky = (particle_boundary = :restitution, normal_restitution = ((1, 0), UNIT, UNIT))
    model = bounce((; start = LONG, options = sticky))
    for y in (3 / 4, 1)
        ps = only(adaptive_yee_particles(step!(model, STEP)))
        @test only.(ps.x)[1:2] == (3, y) && only.(ps.v) == (0, 16, -8)
    end
    # In two rates, each short step has its own budget. The second one needs two contacts.
    refined = (multirate_dt = STEP, refinements = INNER)
    tight = bounce(BOUNCES.specular; refined..., max_wall_contacts = 1)
    check_rejected(() -> step!(tight, STEP), "exceeds its PEC wall contact budget", tight)
    for case in (BOUNCES.specular, BOUNCES.restitution, BOUNCES.mixed)
        close = (; case.options, start = ((23 / 8, 1 / 2, 5 / 4), (prevfloat(8.0), 0, 0)))
        model = bounce(close)
        check_rejected(() -> step!(model, STEP), "interior endpoint rounds onto", model)
    end
end

# The velocity after an inelastic contact is rounded once for each particle.
@testset "Rounded velocities of two particles" begin
    options = (particle_boundary = :restitution, normal_restitution = ((1, 1 // 3), UNIT, UNIT))
    starts = [((23 / 8, 1 / 2, 5 / 4), (v, 0, 0)) for v in (32, 40)]
    model = empic([swarm(starts...; q = 0, m = 2)]; options...)
    step!(model, STEP)
    ps, r = only(adaptive_yee_particles(model)), diagnose(model)
    @test ps.v[1] == [-32 / 3, -40 / 3]
    rounding = sum(v -> (Q(-v / 3)^2 - (v // 3)^2) / 2, (32, 40))
    @test r.wall_velocity_roundoff_work == rounding
    @test r.last_kinetic_change == r.wall_work + rounding
end

@testset "Charge and current with $(options.particle_boundary) walls" for options in (
    (particle_boundary = :specular,),
    (particle_boundary = :specular, multirate_dt = STEP, refinements = INNER),
    BOUNCES.restitution.options,
    BOUNCES.rough.options,
    (
        particle_boundary = :thermal,
        wall_temperature = (((1, 2, 1), (2, 1, 1)), REST, REST),
        wall_seed = 17,
    ),
)
    # The ion meets the lower wall and the electron the upper one, both in the first step.
    species = pair(((0.3, 0.62, 0.86), (-32, 4, -8)), ((2.6, 0.71, 1.27), (48, -8, -4)))
    model = empic(species; options...)
    @test check_step(model).wall_contact_count == 2
    check_step(model)
end

const KINDS_OF_STEPS = ((:thermal, nothing), (:mixed, nothing), (:thermal, STEP), (:mixed, STEP))
@testset "Thermal emission, $law, macro step = $rate" for (law, rate) in KINDS_OF_STEPS
    count, mass = 512, 4
    x_face, y_face = (1 / 4, 1, 4), (2, 1 / 2, 1)
    x_drift, y_drift = (0, 1 / 2, -1 / 4), (1 / 8, 0, 3 / 4)
    # In a corner each normal belongs to one wall. The free direction has the mean temperature
    # and the mean velocity of both walls.
    for (periodic, start, incoming, temperature, drift) in (
        (PLATES, (23 / 8, 0.8, 1.5), (64, 1 / 2, 0), x_face, x_drift),
        (EDGES, (23 / 8, 11 / 8, 1.5), (64, 64, 1 / 2), (1 / 4, 1 / 2, 5 / 2), (0, 0, 1 / 4)),
    )
        faces = periodic == EDGES ? 2 : 1
        second = faces == 2
        options = if law == :thermal
            cold = (1, 1, 1)
            (; wall_temperature = ((cold, x_face), second ? (cold, y_face) : REST, REST))
        else
            y_walls = second ? (:specular, warm(y_face)) : OPEN
            (; wall_laws = ((:specular, warm(x_face)), y_walls, OPEN))
        end
        model = empic(
            [swarm(fill((start, incoming), count)...; q = 0, m = mass)];
            refinements = rate === nothing ? () : INNER,
            periodic,
            particle_boundary = law,
            wall_seed = 17,
            max_wall_contacts = faces * count,
            wall_velocity = ((REST[1], x_drift), second ? (REST[1], y_drift) : REST, REST),
            multirate_dt = rate,
            options...,
        )
        step!(model, STEP)
        ps, r = only(adaptive_yee_particles(model)), diagnose(model)
        @test r.wall_contact_count == faces * count
        for d = 1:3
            variance = temperature[d] / mass
            if d <= faces
                speed = sqrt(pi * variance / 2)
                @test all(<(0), ps.v[d])
                @test near(ps.v[d], -speed, sqrt(2variance - speed^2))
                @test near(abs2.(ps.v[d]), 2variance, 2variance)
            else
                centred = ps.v[d] .- drift[d]
                @test near(centred, 0, sqrt(variance))
                @test near(abs2.(centred), variance, sqrt(2) * variance)
            end
        end
        # The walls receive what the particles lose.
        lost = ntuple(d -> mass // 2 * (count * Q(incoming[d]) - sum(Q, ps.v[d])), 3)
        impulse = r.wall_vector_impulse
        @test maximum(abs, reduce(.+, Iterators.flatten(impulse)) .- lost) < 1e-10
        @test r.wall_work == -(r.wall_heat + r.wall_mechanical_energy)
        @test r.last_kinetic_change == r.wall_work + r.wall_velocity_roundoff_work
        @test abs(r.wall_velocity_roundoff_work) < 1e-10
        @test iszero(r.particle_work_defect_after_wall)
        driven = sum(Q.(x_drift) .* impulse[1][2]) + sum(Q.(y_drift) .* impulse[2][2])
        @test r.wall_mechanical_energy == driven
    end
end

@testset "A sheath emits only what passes it, barrier = $barrier" for barrier in (2048, -2048)
    # The charge is so small that its own field changes no velocity. The normal energies are 8192
    # and 512.
    count, mass, charge = 512, 4, 2.0^-40
    temperature = (256, 1, 4)
    fast, slow = (((23 / 8, 0.8, 1.5), (speed, 1 / 2, 1 / 4)) for speed in (64, 16))
    group(row, first_id) = swarm(fill(row, count)...; q = charge, m = mass, first_id)
    sheath = (law = :sheath, temperature, wall_potential = barrier / charge)
    model = empic(
        [group(fast, 1), group(slow, count + 1)];
        particle_boundary = :mixed,
        wall_laws = ((:specular, sheath), OPEN, OPEN),
        wall_seed = 17,
    )
    step!(model, STEP)
    species, r = adaptive_yee_particles(model), diagnose(model)
    @test r.wall_contact_count == 2count
    for ps in (barrier > 0 ? species[1:1] : species)
        # The energy above the barrier, or above zero, has an exponential distribution.
        excess = mass / 2 .* abs2.(ps.v[1]) .- max(barrier, 0)
        @test all(<(0), ps.v[1]) && all(>(0), excess)
        @test near(excess, temperature[1], temperature[1])
        for d = 2:3
            @test near(ps.v[d], 0, sqrt(temperature[d] / mass))
            @test near(abs2.(ps.v[d]), temperature[d] / mass, sqrt(2) * temperature[d] / mass)
        end
    end
    barrier > 0 && @test all(d -> all(==((-16, 1 / 2, 1 / 4)[d]), species[2].v[d]), 1:3)
    lost = 2 * (count * (64 + 16) - sum(ps -> sum(Q, ps.v[1]), species))
    @test r.wall_vector_impulse[1][2][1] ≈ lost rtol = 1e-12
end

@testset "A group of steps adds up the transfers to the walls" begin
    flat(x) = x isa Tuple ? reduce(vcat, map(flat, x)) : [x]
    thermal = (
        particle_boundary = :thermal,
        wall_temperature = ((((1, 2, 1), (2, 1, 1))), REST, REST),
        wall_seed = 5,
        wall_velocity = (((0, 0, 0), (0, 1, 2)), REST, REST),
    )
    for (name, options) in (
        :subcycle_thermal_wall => thermal,
        :subcycle_mixed_wall => BOUNCES.rough.options,
        :last_subcycle => BOUNCES.specular.options,
    )
        species = [swarm(((2.6, 0.6, 0.8), (48, 8, 4)), ((0.4, 0.6, 0.8), (-32, 8, 4)); m = 3)]
        single, group = empic(species; options...), empic(species; options...)
        steps = map(_ -> diagnose(step!(single, STEP)), 1:2)
        step!(group, 2STEP; substeps = 2)
        @test agree(single, group)
        name == :last_subcycle && continue
        sums = getproperty(diagnose(group), name)
        for key in (:wall_vector_impulse, :wall_heat_by_face, :wall_mechanical_energy_by_face)
            @test flat(sums[key]) == sum(r -> flat(r[key]), steps)
        end
        @test sums.wall_contact_count == sum(r -> r.wall_contact_count, steps) >= 2
    end
end

@testset "Invalid walls" begin
    build(policy; options...) = () -> empic(pair(); particle_boundary = policy, options...)
    mixed(face; options...) = build(:mixed; wall_laws = ((:specular, face), OPEN, OPEN), options...)
    hot, moving = ((1, 1, 1), (1, 1, 1)), ((0, 0, 0), (0, 1, 0))
    thermal(; options...) = build(:thermal; wall_seed = 1, options...)
    check_inputs(
        "coefficient is outside [0, 1]" =>
            build(:restitution; normal_restitution = ((1, 2), UNIT, UNIT)),
        "nonunit restitution requires" =>
            build(:restitution; normal_restitution = (UNIT, (1, 0), UNIT)),
        "nonunit restitution requires" =>
            build(:specular; normal_restitution = ((1, 0), UNIT, UNIT)),
        "seed require the thermal" => build(:specular; wall_seed = 1),
        "thermal particle boundaries require a PEC face" => thermal(periodic = PERIODIC),
        "requires three diagonal components" => thermal(wall_temperature = 1),
        "require wall_seed" => build(:thermal; wall_temperature = (hot, REST, REST)),
        "positive on PEC faces and zero" => thermal(wall_temperature = (hot, hot, REST)),
        "positive on PEC faces and zero" => thermal(wall_temperature = (REST, REST, REST)),
        "requires a thermal or mixed" => build(:specular; wall_velocity = (moving, REST, REST)),
        "requires three components" =>
            thermal(wall_temperature = (hot, REST, REST), wall_velocity = 1),
        "tangent to PEC faces" => thermal(
            wall_temperature = (hot, REST, REST),
            wall_velocity = (((0, 0, 0), (1, 0, 0)), REST, REST),
        ),
        "must survive conversion" => thermal(
            wall_temperature = (hot, REST, REST),
            wall_velocity = (((0, 0, 0), (0, 1 // big(2)^1200, 0)), REST, REST),
        ),
        "requires the mixed" => build(:specular; wall_laws = (OPEN, OPEN, OPEN)),
        "mixed adaptive EMPIC walls require a PEC face" =>
            build(:mixed; periodic = PERIODIC, wall_laws = (OPEN, OPEN, OPEN)),
        "requires lower/upper faces for each axis" => build(:mixed; wall_laws = 1),
        "requires a lower/upper pair" => build(:mixed; wall_laws = (1, OPEN, OPEN)),
        "periodic faces require wall_laws=nothing" =>
            build(:mixed; wall_laws = ((:specular, :specular), (:specular, nothing), OPEN)),
        "PEC faces require a wall law" => mixed(nothing),
        "requires only its law parameters" => mixed((law = :soft,)),
        "restitution coefficient is outside [0, 1]" => mixed(bouncy(2)),
        "tangential restitution is outside [0, 1]" => mixed(bouncy(1; tangential = 2)),
        "needs three positive temperatures" => mixed(warm((1, 0, 1)); wall_seed = 1),
        "sheath potential must be finite" =>
            mixed((law = :sheath, temperature = (1, 1, 1), wall_potential = Inf); wall_seed = 1),
        "diffuse wall laws require wall_seed" => mixed(warm((1, 1, 1))),
        "wall_seed requires a diffuse face" => mixed(:specular; wall_seed = 1),
        "temperatures belong to wall_laws" =>
            mixed(:specular; wall_temperature = (hot, REST, REST)),
        "requires rough, thermal or sheath material" =>
            mixed(:specular; wall_velocity = (moving, REST, REST)),
        "requires rough, thermal or sheath material" =>
            mixed(:specular; wall_velocity = (reverse(moving), REST, REST)),
    )
end
