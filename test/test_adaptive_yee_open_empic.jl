module TestAdaptiveYeeOpenEMPIC
using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# The expected values use no launch, deposition or gather routine. Whitney
# nodal shapes reproduce linear functions, so the total and first moment of the
# nodal charge follow from particle and wall positions on every refinement. With
# x as the only conducting axis, the uniform x field has no curl and no part
# tangential to a plate, so the total x displacement changes by -sum(q w dx).
const LENGTH = 3
const DT = 1 / 64
const PLATES = (false, true, true)
const EDGES = (false, false, true)
# Refine the cell that holds every launch point on the lower x plate.
const REFINED = ((0, (1, 2, 2)),)

exact(values) = map(Q, values)
moment(q, w, x) = map(value -> Q(q) * Q(w) * value, x)

function same(a, b)
    typeof(a) === typeof(b) || return false
    a isa Union{Number,Symbol,AbstractString,Nothing,AbstractDict} && return isequal(a, b)
    a isa AbstractArray && return axes(a) == axes(b) && all(splat(same), zip(a, b))
    return all(i -> same(getfield(a, i), getfield(b, i)), 1:fieldcount(typeof(a)))
end

rows(ps) = (ps.x, ps.v, ps.weight, ps.id, ps.tag)
state(model) =
    deepcopy((map(rows, adaptive_yee_particles(model)), adaptive_maxwell_diagnostics(model)))

function resident(q, m, id, x, v)
    ps = ParticleSet{3,Float64}(1; q, m)
    ps.weight[1], ps.id[1] = 1 / 2, id
    foreach((a, value) -> a[1] = value, ps.x, x)
    foreach((a, value) -> a[1] = value, ps.v, v)
    return ps
end

function fixture(periodic; refinements = (), options...)
    mesh = CartesianAMRHierarchy((3, 3, 3), ntuple(_ -> Float64(LENGTH), 3), refinements; periodic)
    species = [
        resident(1.0, 4.0, 7, (1.25, 1.375, 1.125), (0.25, -0.5, 0.125)),
        resident(-0.5, 1.0, 3, (1.75, 1.25, 1.5), (-0.5, 0.25, 0.75)),
    ]
    return AdaptiveYeeEMPIC(
        AdaptiveYeeCoupling(mesh),
        species;
        particle_boundary = :open,
        options...,
    )
end

kinetic(species) = sum(species) do ps
    sum(eachindex(ps.weight); init = zero(Q)) do p
        Q(ps.m) * Q(ps.weight[p]) * sum(v -> Q(v[p])^2, ps.v) / 2
    end
end

# Total x displacement and the sum of its absolute terms.
function displacement(model)
    edges = model.coupling.topology.edges
    electric = exact(adaptive_maxwell_diagnostics(model).electric)
    pairing = H._ayh_apply(model._sourced._field._hodge.electric, electric)
    terms = [
        pairing[i] * (edge.upper[1] - edge.lower[1]) for
        (i, edge) in enumerate(edges) if edge.axis == 1
    ]
    return sum(terms), sum(abs, terms)
end

# One launch: its particle properties, opening row and first flight.
function flight(species, row)
    x, v, h = exact(row.position), exact(row.velocity), Q(DT)
    hits = [(LENGTH - x[d]) / v[d] for d = 1:3 if iszero(x[d]) && v[d] > 0]
    captured = minimum(hits) <= h
    elapsed = captured ? minimum(hits) : h
    ps = species[row.population]
    finish = map((a, u) -> a + elapsed * u, x, v)
    energy = Q(ps.m) * Q(row.weight) * sum(abs2, v) / 2
    return (; ps.q, ps.m, row.weight, x, v, finish, elapsed, captured, energy)
end

function check_step(model, launches)
    before = adaptive_yee_particles(model)
    displaced, scale = displacement(model)
    flights = map(row -> flight(before, row), launches)
    step!(model, DT; emissions = launches)
    after = adaptive_yee_particles(model)
    result = adaptive_maxwell_diagnostics(model)

    total, first_moment, shift = zero(Q), (zero(Q), zero(Q), zero(Q)), zero(Q)
    for (s, (a, b)) in enumerate(zip(before, after))
        n = length(a.weight)
        born = [f for (row, f) in zip(launches, flights) if row.population == s && !f.captured]
        @test length(b.weight) == n + length(born)
        @test b.id[1:n] == a.id
        for p in eachindex(b.weight)
            x = ntuple(d -> Q(b.x[d][p]), 3)
            start = p <= n ? ntuple(d -> Q(a.x[d][p]), 3) : born[p-n].x
            p > n && @test x == born[p-n].finish
            p > n && @test b.weight[p] == born[p-n].weight
            total += Q(b.q) * Q(b.weight[p])
            first_moment = map(+, first_moment, moment(b.q, b.weight[p], x))
            shift += Q(b.q) * Q(b.weight[p]) * (x[1] - start[1])
        end
    end
    # A launch leaves the opposite charge on its plate and a capture adds its
    # charge at the contact point.
    for f in flights
        total -= Q(f.q) * Q(f.weight)
        first_moment = map(-, first_moment, moment(f.q, f.weight, f.x))
        f.captured || continue
        total += Q(f.q) * Q(f.weight)
        first_moment = map(+, first_moment, moment(f.q, f.weight, f.finish))
        shift += Q(f.q) * Q(f.weight) * (f.finish[1] - f.x[1])
    end
    vertices = model.coupling.topology.vertices
    @test sum(result.charge) == total
    for d = 1:3
        nodal = sum(result.charge[i] * vertices[i][d] for i in eachindex(vertices))
        @test nodal == first_moment[d]
    end
    if model.coupling.topology.periodic_axes == PLATES
        updated, updated_scale = displacement(model)
        @test abs(updated - displaced + shift) <= 64 * eps() * (scale + updated_scale)
    end
    charge_scale = sum(abs, result.charge)
    @test all(r -> abs(r) <= 64 * eps() * charge_scale, result.electric_gauss_defect)

    @test result.last_kinetic_change == kinetic(after) - kinetic(before)
    launched = sum(f -> f.energy, flights)
    collected = sum(f -> f.energy, filter(f -> f.captured, flights); init = zero(Q))
    @test result.emitted.launch_energy == launched
    @test result.wall_work == launched - collected
    return result, flights
end

@testset "Prescribed adaptive Yee launches keep charge, current and energy" begin
    # One slow ion survives. One fast electron crosses the gap at 3/4 of the step.
    slow = (
        population = 1,
        position = (0.0, 1.25, 1.375),
        velocity = (2.0, 1.0, -0.5),
        weight = 1 / 16,
        tag = 5,
    )
    quick = (
        population = 2,
        position = (0.0, 1.5, 1.625),
        velocity = (256.0, 16.0, -16.0),
        weight = 1 / 32,
    )
    for refinements in ((), REFINED)
        model = fixture(PLATES; refinements)
        result, flights = check_step(model, (slow, quick))
        @test [f.captured for f in flights] == [false, true]
        event = only(result.wall_events)
        @test event.id == 9 && event.population == 2 && event.parameter == 3 // 4
        @test event.sides == (1, 0, 0) && event.point == (3, 27 // 16, 23 // 16)
        ions = adaptive_yee_particles(model)[1]
        @test ions.id == [7, 8] && ions.tag[2] == 5
        @test result.emitted.cumulative_count == [1, 1]
        @test result.collected.cumulative_count == [0, 1]
        # A later step without launches reports none and keeps the inventory.
        isempty(refinements) || continue
        step!(model, DT)
        later = adaptive_maxwell_diagnostics(model).emitted
        @test isempty(later.events) && iszero(later.launch_energy)
        @test later.cumulative_count == [1, 1] && later.last_issued_id == 9
    end
end

@testset "Corner launches share faces and the contact budget" begin
    # The marker leaves one corner and reaches the opposite one, which uses two
    # contacts at each end.
    corner = (
        population = 1,
        position = (0.0, 0.0, 1.25),
        velocity = (256.0, 256.0, 16.0),
        weight = 1 / 32,
    )
    model = fixture(EDGES; max_wall_contacts = 4)
    result, flights = check_step(model, (corner,))
    event = only(result.wall_events)
    @test event.sides == (1, 1, 0) && event.parameter == 3 // 4
    f = only(flights)
    momentum = moment(f.m, f.weight, f.v)
    for faces in (result.emitted.last_faces[1, 1:2], result.collected.last_faces[2, 1:2])
        for amount in faces
            @test amount.charge == Q(f.q) * Q(f.weight) / 2
            @test amount.momentum == map(p -> p / 2, momentum)
            @test amount.energy == f.energy / 2
        end
    end
    @test result.wall_contact_count == 4
    # The plates give and take the same momentum over the crossing.
    impulses = [result.wall_vector_impulse[d][side] for d = 1:3 for side = 1:2]
    @test reduce((a, b) -> map(+, a, b), impulses) == (0, 0, 0)

    tight = fixture(EDGES; max_wall_contacts = 3)
    initial = state(tight)
    @test_throws ArgumentError step!(tight, DT; emissions = (corner,))
    @test same(state(tight), initial)
end

@testset "Invalid adaptive Yee launches leave the state unchanged" begin
    good = (
        population = 1,
        position = (0.0, 1.25, 1.375),
        velocity = (2.0, 0.0, 0.0),
        weight = 1 / 16,
    )
    collector_faces = ((true, false), (false, false), (false, false))
    model = fixture(PLATES; collector_faces)
    initial = state(model)
    for change in (
        (velocity = (-2.0, 0.0, 0.0),),
        (velocity = (0.0, 1.0, 0.0),),
        (velocity = (NaN, 0.0, 0.0),),
        (velocity = (256.0, 0.0, 0.0),), # reaches the plate that does not collect
        (position = (0.5, 1.25, 1.375),),
        (position = (0.5, 0.0, 1.375),), # periodic seam, not a plate
        (position = (0.0, 3.0, 1.375),),
        (weight = 0.0,),
        (population = 3,),
        (tag = -1,),
        (speed = 1.0,),
    )
        # A valid first row must roll back with the invalid second one.
        launches = (good, merge(good, change))
        @test_throws ArgumentError step!(model, DT; emissions = launches)
        @test same(state(model), initial)
    end
    step!(model, DT; emissions = (good,))
    @test adaptive_yee_particles(model)[1].id == [7, 8]
end

# Weight flux through the 3 by 3 plate rises and falls linearly over four
# steps. The supplied markers after each step are 7/10 of 1, 4, 7 and 8.
const MARKER = 1 / 64
const PULSE = (times = (0, 1 // 32, 1 // 16), values = (0, 14 // 45, 0))
const ISSUED = (0, 2, 4, 5)
pulse(; options...) = (;
    seed = 42,
    sources = ((
        population = 2,
        axis = 1,
        side = :lower,
        flux = PULSE,
        weight = MARKER,
        temperature = (0.25, 0.5, 1.0),
        drift = (0.125, -0.25),
    ),),
    options...,
)

@testset "Thermal inflow counts, grouping, restart and rollback" begin
    model = fixture(PLATES; thermal_inflow = pulse())
    restarted = fixture(PLATES; thermal_inflow = pulse())
    for (k, issued) in enumerate(ISSUED)
        step!(model, DT)
        result = adaptive_maxwell_diagnostics(model)
        @test result.emitted.cumulative_count == [0, issued]
        phase = only(result.thermal_inflow.schedule)
        @test phase.count == issued
        @test phase.carry == ((7 // 10) * (1, 4, 7, 8)[k] - issued) * Q(MARKER)
        k == 2 && mktempdir() do dir
            path = joinpath(dir, "thermal.chk")
            save_checkpoint(path, model)
            load_checkpoint!(restarted, path)
        end
    end
    foreach(_ -> step!(restarted, DT), 1:2)
    @test same(state(restarted), state(model))

    grouped = fixture(PLATES; thermal_inflow = pulse())
    step!(grouped, 4 * DT; substeps = 4)
    @test same(state(grouped)[1], state(model)[1])
    single, group = adaptive_maxwell_diagnostics(model), adaptive_maxwell_diagnostics(grouped)
    for name in (:time, :step, :electric, :magnetic, :charge, :emitted, :collected)
        @test same(getproperty(group, name), getproperty(single, name))
    end
    @test [length(batch.events) for batch in group.thermal_inflow.openings] == [0, 2, 2, 1]

    # The second interval needs two births, so the whole group must roll back.
    limited = fixture(PLATES; thermal_inflow = pulse(; max_births = 1))
    initial = state(limited)
    @test_throws ArgumentError step!(limited, 4 * DT; substeps = 4)
    @test same(state(limited), initial)
    step!(limited, DT)
    @test adaptive_maxwell_diagnostics(limited).step == 1
end

@testset "Thermal launches follow the flux-weighted face distribution" begin
    # An upper y source checks the Cartesian order of unequal temperatures and
    # the tangent order (x, z) of the drift. Bounds are five standard errors.
    temperature, drift, n = (0.25, 1.0, 4.0), (0.5, -0.25), 4096
    source = (; population = 1, axis = 2, side = :upper, flux = 1, weight = MARKER)
    thermal = (seed = 11, sources = (merge(source, (; temperature, drift)),))
    model = fixture(EDGES; thermal_inflow = thermal)
    species = adaptive_yee_particles(model)
    schedule = ((count = BigInt(n), previous = BigInt(0), carry = zero(Q)),)
    births = collect(H._aep_thermal_birth_rows(model, species, schedule, 1, Q(DT)))
    @test length(births) == n
    near(values, mean, deviation) = abs(sum(values) / n - mean) <= 5 * deviation / sqrt(n)
    variance = map(t -> t / species[1].m, temperature)
    velocity = ntuple(d -> [birth.velocity[d] for birth in births], 3)
    position = ntuple(d -> [birth.position[d] for birth in births], 3)
    @test all(==(LENGTH), position[2]) && all(<(0), velocity[2])
    mean_speed = sqrt(pi * variance[2] / 2)
    @test near(velocity[2], -mean_speed, sqrt(2 * variance[2] - mean_speed^2))
    @test near(abs2.(velocity[2]), 2 * variance[2], 2 * variance[2])
    for (d, mean) in ((1, drift[1]), (3, drift[2]))
        @test near(velocity[d], mean, sqrt(variance[d]))
        @test near(abs2.(velocity[d] .- mean), variance[d], sqrt(2) * variance[d])
        @test all(x -> 0 < x < LENGTH, position[d])
        @test near(position[d], LENGTH / 2, LENGTH / sqrt(12))
    end
end
end
