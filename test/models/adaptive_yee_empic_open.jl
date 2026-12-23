# Particles that conducting walls of an adaptive Yee mesh collect or launch.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/adaptive_yee_empic.jl")

const ION = ((1.25, 0.62, 0.86), (0.25, -0.5, 0.125))
const ELECTRON = ((1.75, 0.71, 1.27), (-0.5, 0.25, 0.75))
residents() = pair(ION, ELECTRON)
opened(species = residents(); options...) = empic(species; particle_boundary = :open, options...)
energy(m, w, v) = Q(m) * Q(w) * sum(abs2, Q.(v)) / 2

@testset "A wall collects charge and energy, $policy" for policy in (:capture, :open)
    # The first ion reaches the lower wall and the electron the upper one. The second ion stays.
    ions = swarm(((0.1, 0.62, 0.86), (-16, 4, 2)), ((1.2, 0.41, 0.93), (3, 2, 1)); m = 4)
    electron = swarm(((2.8, 0.71, 1.27), (48, -8, 4)); q = -1 / 2, weight = 1, first_id = 3)
    model = empic([ions, electron]; refinements = INNER, particle_boundary = policy)
    r = check_step(model)
    @test length.(getproperty.(adaptive_yee_particles(model), :id)) == [1, 0]
    # The events are in the order of time. The fields change the velocities only a little.
    @test [(e.population, e.particle, e.id) for e in r.wall_events] == [(2, 1, 3), (1, 1, 1)]
    for (e, sign, v) in zip(r.wall_events, (1, -1), ((48, -8, 4), (-16, 4, 2)))
        @test e.sides == (sign, 0, 0) && e.point[1] == (sign > 0 ? 3 : 0)
        @test e.point == Q.(e.start) .+ e.parameter * Q(STEP) .* Q.(e.incoming)
        @test maximum(abs, e.incoming .- v) < 1e-2
    end
    energies = [energy(e.population == 1 ? 4 : 1, e.weight, e.incoming) for e in r.wall_events]
    @test r.wall_energy == -r.wall_work == sum(energies)
    @test r.collected.cumulative_count == [1, 1] && r.collected.count == 2
    @test r.collected.cumulative_population_charge == [1 // 2, -1 // 2]
    @test r.collected.last_faces[2, 1].energy == energies[1]
    @test r.collected.last_faces[1, 1].momentum == Q(2) .* Q.(r.wall_events[2].incoming)
    @test sum(r.collected.surface_charge) == 0 && any(!iszero, r.collected.surface_charge)
    later = check_step(model)
    @test later.wall_contact_count == 0 && later.collected.cumulative_count == [1, 1]
end

@testset "Launches keep charge, current and energy" begin
    # One slow ion stays. One fast electron crosses the box in three quarters of the step.
    slow = (
        population = 1,
        position = (0.0, 0.52, 0.93),
        velocity = (2.0, 1.0, -0.5),
        weight = 1 / 16,
        tag = 5,
    )
    quick = (
        population = 2,
        position = (0.0, 0.5, 1.0),
        velocity = (256.0, 16.0, -16.0),
        weight = 1 / 32,
    )
    for refinements in ((), INNER)
        model = opened(; refinements)
        r = check_step(model; emissions = (slow, quick))
        event = only(r.wall_events)
        @test (event.id, event.population, event.particle, event.parameter) == (4, 2, 2, 3 // 4)
        @test event.sides == (1, 0, 0) && event.point == (3, 11 // 16, 13 // 16)
        ions = adaptive_yee_particles(model)[1]
        @test ions.id == [1, 3] && ions.tag[2] == 5 && ions.weight[2] == 1 / 16
        @test place(ions, 2) == Q.(slow.position .+ slow.velocity .* STEP)
        @test r.emitted.cumulative_count == [1, 1] && r.collected.cumulative_count == [0, 1]
        launched = energy(4, 1 / 16, slow.velocity) + energy(1, 1 / 32, quick.velocity)
        @test r.emitted.launch_energy == launched
        @test r.wall_work == launched - energy(1, 1 / 32, quick.velocity)
        later = check_step(model).emitted
        @test isempty(later.events) && iszero(later.launch_energy)
        @test later.cumulative_count == [1, 1] && later.last_issued_id == 4
    end
end

@testset "Two walls share a launch from their corner" begin
    corner = (population = 1, position = (0, 0, 5 / 4), velocity = (256, 128, 16), weight = 1 / 32)
    model = opened(; periodic = EDGES, max_wall_contacts = 4)
    r = check_step(model; emissions = [corner])
    @test only(r.wall_events).sides == (1, 1, 0) && only(r.wall_events).parameter == 3 // 4
    momentum = 4 // 32 .* (256, 128, 16)
    for faces in (r.emitted.last_faces[1, 1:2], r.collected.last_faces[2, 1:2]), amount in faces
        @test amount.charge == 1 // 64
        @test amount.momentum == momentum .// 2
        @test amount.energy == energy(4, 1 / 32, corner.velocity) / 2
    end
    @test r.wall_contact_count == 4
    @test reduce(.+, Iterators.flatten(r.wall_vector_impulse)) == (0, 0, 0)
    tight = opened(; periodic = EDGES, max_wall_contacts = 3)
    check_rejected("exceed the contact budget", tight) do
        step!(tight, STEP; emissions = [corner])
    end
end

@testset "A launch crosses the periodic axis and ends at the neighboring wall" begin
    # Half a step leads from the lower x wall to the upper y wall and over the end of the z axis.
    row = (population = 2, position = (0, 1, 35 / 16), velocity = (32, 64, 16), weight = 1 / 32)
    model = opened(; periodic = EDGES, max_wall_contacts = 2)
    r = check_step(model; emissions = [row], wraps = true)
    event = only(r.wall_events)
    @test (event.id, event.sides, event.parameter) == (3, (0, 1, 0), 1 // 2)
    @test event.point[1:2] == (1 / 4, 3 / 2) && mod(event.point[3], 9 // 4) == 1 // 16
    @test r.emitted.last_faces[1, 1].charge == r.collected.last_faces[2, 2].charge == -1 // 64
    @test r.emitted.launch_energy == r.collected.last_faces[2, 2].energy
end

@testset "Invalid launches" begin
    good = (population = 1, position = (0, 1 / 2, 5 / 4), velocity = (2, 0, 0), weight = 1 / 16)
    lower_only = ((true, false), (false, false), (false, false))
    model = opened(; collector_faces = lower_only, max_wall_contacts = 3)
    launch(rows) = () -> step!(model, STEP; emissions = rows)
    for (message, change) in (
        "point inward" => (velocity = (-2, 0, 0),),
        "point inward" => (velocity = (0, 1, 0),),
        "emission velocity" => (velocity = (NaN, 0.0, 0.0),),
        "outside collector_faces" => (velocity = (256, 0, 0),),
        "must start on PEC" => (position = (1 / 2, 1 / 2, 5 / 4),),
        "must start on PEC" => (position = (1 / 2, 0, 5 / 4),),
        "outside the represented domain" => (position = (0, 3 / 2, 5 / 4),),
        "three real components" => (position = (0, 0),),
        "emission weight" => (weight = 0,),
        "existing adaptive EMPIC population" => (population = 3,),
        "must fit in UInt32" => (tag = -1,),
        "with optional tag" => (speed = 1,),
    )
        # A valid first row must not leave a trace.
        check_rejected(launch((good, merge(good, change))), message, model)
    end
    check_rejected(launch(fill(good, 4)), "exceed the contact budget", model)
    check_rejected(launch(good), "ordered tuple or one-based vector", model)
    check_step(model; emissions = (good,))
    @test adaptive_yee_particles(model)[1].id == [1, 3]

    row = ((1.4, 0.6, 0.8), (0, 0, 0))
    last = opened([swarm(row; first_id = typemax(UInt64))])
    check_rejected("exhausted particle IDs", last) do
        step!(last, STEP; emissions = (good,))
    end
    message = "globally unique positive initial IDs"
    @test_throws message opened([swarm(row), swarm(row)])
    @test_throws message opened([swarm(row; first_id = 0)])
    leaving = opened([swarm(((2.9, 0.6, 0.8), (32, 0, 0)))]; collector_faces = lower_only)
    check_rejected(() -> step!(leaving, STEP), "outside collector_faces", leaving)
    # Two walls at once need two contacts, a start on a wall is not possible.
    falling = [swarm(((2, 1, 5 / 4), (128, 64, 40)); q = 0)]
    tight = empic(falling; periodic = EDGES, particle_boundary = :capture, max_wall_contacts = 1)
    check_rejected(() -> step!(tight, STEP), "exceeds its contact budget", tight)
    @test_throws "outside its admitted" opened([swarm(((0, 0.6, 0.8), (1, 0, 0)))])
end

# The flux through a wall rises and falls linearly over four steps. In units of a marker, the
# wall then has supplied 7/10 of 1, 4, 7 and 8.
const MARKER = 1 / 64
const PULSE = (times = (0, 2STEP, 4STEP), values = (0, 112 // 135, 0))
const SOURCE = (
    population = 2,
    axis = 1,
    side = :lower,
    flux = PULSE,
    weight = MARKER,
    temperature = (1 / 4, 1 / 2, 1),
    drift = (1 / 8, -1 / 4),
)
inflow(changes...; options...) =
    (; seed = 42, sources = map(change -> merge(SOURCE, change), changes), options...)

@testset "A pulse supplies whole markers and keeps the rest" begin
    model, group = (opened(; thermal_inflow = inflow((;))) for _ = 1:2)
    births = map(1:4) do k
        single = check_step(model; wraps = true)
        issued = (0, 2, 4, 5)[k]
        phase = only(single.thermal_inflow.schedule)
        @test single.emitted.cumulative_count == [0, issued] && phase.count == issued
        @test phase.carry == (7 // 10 * (1, 4, 7, 8)[k] - issued) * Q(MARKER)
        length(single.emitted.events)
    end
    step!(group, 4STEP; substeps = 4)
    @test agree(model, group)
    r, last_one = diagnose(group), diagnose(model)
    for name in (:emitted, :collected)
        @test isempty(differences(contents(r[name]), contents(last_one[name])))
    end
    @test [length(batch.events) for batch in r.thermal_inflow.openings] == births == [0, 2, 2, 1]

    # The second step needs two markers. The whole group is then refused.
    limited = opened(; thermal_inflow = inflow((;); max_births = 1))
    check_rejected("per-inner birth limit", limited) do
        step!(limited, 4STEP; substeps = 4)
    end
    @test diagnose(step!(limited, STEP)).step == 1
end

@testset "A finite stock ends the supply" begin
    # The flux supplies two markers in each step. The last source has none to give.
    flux = 2 * Q(MARKER) / (Q(STEP) * 27 // 8)
    upper = (; flux, side = :upper, population = 1)
    sources = ((; flux, capacity = 3), upper, (; flux, capacity = 0))
    model = opened(; thermal_inflow = inflow(sources...))
    for (k, used) in enumerate((2, 3, 3))
        stock = check_step(model; wraps = true).thermal_inflow.stock
        @test (stock[1].used, stock[1].remaining, stock[1].capacity) == (used, 3 - used, 3)
        @test stock[1].last_births == used - (0, 2, 3)[k]
        @test stock[1].emitted_weight == used * Q(MARKER)
        @test stock[1].face == (1, :lower) && stock[2].face == (1, :upper)
        @test stock[2].used == 2k && stock[2].remaining === nothing
        @test stock[3].used == stock[3].last_births == stock[3].remaining == 0
    end
    row = (population = 1, position = (0, 1 / 2, 1), velocity = (1, 0, 0), weight = 1)
    check_rejected("finite thermal stock cannot be bypassed", model) do
        step!(model, STEP; emissions = (row,))
    end
end

@testset "Launched particles follow the flux of a Maxwellian" begin
    # Neutral markers leave a part of the upper y wall and all of the lower x wall. The
    # temperature and the drift of the first source change from one opening to the next.
    count, mass = 256, 4
    cold, warm, slow, fast = (1 / 4, 1, 4), (3 / 4, 3, 2), (1 / 2, -1 / 4), (3 / 2, 3 / 4)
    middle_of(a, b) = (a .+ b) ./ 2
    flux(area) = count * Q(MARKER) / (Q(STEP) * area)
    knots(values...) = (; times = (0, 2STEP), values)
    parts = (
        axis = 2,
        side = :upper,
        patch = ((1 / 2, 2), (1 / 4, 1)),
        flux = flux(9 // 8),
        temperature = knots(cold, warm),
        drift = knots(slow, fast),
        tag = 3,
    )
    sources = map(change -> (; population = 1, change...), (parts, (; flux = flux(27 // 8))))
    model = opened(
        [swarm(((1.4, 0.6, 0.8), (0, 0, 0)); q = 0, m = mass)];
        periodic = EDGES,
        thermal_inflow = inflow(sources...),
    )
    for k = 1:2
        events = diagnose(step!(model, STEP)).emitted.events
        @test length(events) == 2count
        temperature = k == 1 ? cold : middle_of(cold, warm)
        drift = k == 1 ? slow : middle_of(slow, fast)
        first_part = (events[1:count], 2, 3 / 2, (1, 3), temperature, drift, parts.patch)
        face = ((0, 3 / 2), (0, 9 / 4))
        second = (events[count+1:end], 1, 0, (2, 3), SOURCE.temperature, SOURCE.drift, face)
        for (rows, normal, wall, tangents, temperature, drift, area) in (first_part, second)
            @test all(e -> e.point[normal] == wall && e.weight == MARKER, rows)
            @test all(e -> e.tag == (normal == 2 ? 3 : 0), rows)
            speeds = [(wall > 0 ? -1 : 1) * e.velocity[normal] for e in rows]
            variance = temperature[normal] / mass
            mean = sqrt(pi * variance / 2)
            @test all(>(0), speeds) && near(speeds, mean, sqrt(2variance - mean^2))
            @test near(abs2.(speeds), 2variance, 2variance)
            for (d, u, (lower, upper)) in zip(tangents, drift, area)
                centred = [e.velocity[d] - u for e in rows]
                @test near(centred, 0, sqrt(temperature[d] / mass))
                @test near(abs2.(centred), temperature[d] / mass, sqrt(2) * temperature[d] / mass)
                x = [e.point[d] for e in rows]
                @test all(x -> lower < x < upper, x)
                @test near(x, (lower + upper) / 2, (upper - lower) / sqrt(12))
            end
        end
    end
end

@testset "A group of steps adds up collected and launched particles" begin
    ions = swarm(((0.3, 0.62, 0.86), (-32, 4, 2)), ((0.7, 0.41, 0.93), (-32, 2, 1)); m = 4)
    row = (population = 1, position = (0, 0.5, 1), velocity = (112, 0, 0), weight = 1 / 8)
    for (policy, options) in ((:capture, (;)), (:open, (; emissions = (row,))))
        single, group = (empic([deepcopy(ions)]; particle_boundary = policy) for _ = 1:2)
        steps = [diagnose(step!(single, STEP; options...)), diagnose(step!(single, STEP))]
        step!(group, 2STEP; substeps = 2, options...)
        @test agree(single, group)
        r = diagnose(group)
        @test r.subcycle_capture.count == [policy == :open ? 3 : 2]
        @test r.subcycle_capture.count == r.collected.cumulative_count
        events = reduce(vcat, map(s -> s.wall_events, steps))
        collected = sum(e -> energy(4, e.weight, e.incoming), events)
        @test r.subcycle_capture.wall_energy == collected
        policy == :open && @test r.subcycle_wall_work == sum(s -> s.wall_work, steps)
    end
end

@testset "Invalid collectors and sources" begin
    build(; options...) = () -> opened(; options...)
    source(; options...) = build(; thermal_inflow = inflow((; options...)))
    thermal(input) = build(; thermal_inflow = input)
    all_faces = ((true, true), (true, true), (true, true))
    check_inputs(
        "requires capture or open" => () -> empic(residents(); collector_faces = all_faces),
        "requires Boolean lower/upper pairs" => build(collector_faces = 1),
        "periodic faces cannot collect" => build(collector_faces = all_faces),
        "requires particle_boundary=:open" =>
            () -> empic(residents(); particle_boundary = :capture, thermal_inflow = inflow((;))),
        "requires seed and sources" => thermal((; seed = 1)),
        "seed must be an integer" => thermal(inflow((;); seed = 1.5)),
        "max_births" => thermal(inflow((;); max_births = 0)),
        "ordered nonempty list" => thermal((seed = 1, sources = ())),
        "source requires population" => source(speed = 1),
        "positive Int index" => source(population = 0),
        "names a missing population" => source(population = 3),
        "axis must be 1, 2 or 3" => source(axis = 4),
        "requires a PEC face on the source axis" => source(axis = 2),
        "side must be :lower or :upper" => source(side = :left),
        "flux must be finite and positive" => source(flux = 0),
        "marker weight" => source(weight = 0),
        "three Cartesian thermal energies" => source(temperature = 1),
        "inflow temperature" => source(temperature = (1, 0, 1)),
        "two tangential velocities" => source(drift = 1),
        "inflow drift" => source(drift = (Inf, 0.0)),
        "tag must fit in UInt32" => source(tag = -1),
        "nonnegative Int marker count" => source(capacity = -1),
        "patch requires" => source(patch = 1),
        "patch bounds must be finite" => source(patch = ((0.0, Inf), (0, 1))),
        "strictly ordered within the face" => source(patch = ((0, 2), (0, 1))),
        "no strictly interior grid coordinate" => source(patch = ((1, nextfloat(1.0)), (0, 1))),
    )
    # A patch that is the whole face is the same as no patch.
    whole = opened(; thermal_inflow = inflow((; patch = ((0, 3 / 2), (0, 9 / 4)))))
    plain = opened(; thermal_inflow = inflow((;)))
    foreach(model -> step!(model, 2STEP; substeps = 2), (whole, plain))
    @test agree(whole, plain)
end
