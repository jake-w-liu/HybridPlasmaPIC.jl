module TestAdaptiveMaxwell
using HybridPlasmaPIC, Test
include("adaptive_yee_oracle.jl")
using .AdaptiveYeeOracle: Q, exact, gauss_holds, hierarchy, same

const PEC, PERIODIC = (false, false, false), (true, true, true)
# The refined cell [1,2]^3 touches no conducting wall. Its mesh admits fine
# steps below 0.051 and coarse kicks below 0.059.
const INNER = ((0, (2, 2, 2)),)
const STEP = 1 / 32
diagnose = adaptive_maxwell_diagnostics
topology_of(periodic, refinements = INNER) = AdaptiveYeeTopology(hierarchy(periodic, refinements))
extent(entity, d) = entity.upper[d] - entity.lower[d]
middle(entity, d) = (entity.lower[d] + entity.upper[d]) / 2
area(face) = prod(d -> d == face.axis ? one(Q) : extent(face, d), 1:3)
along(topology, field) = [field[e.axis] * extent(e, e.axis) for e in topology.edges]
moment(topology, q) = ntuple(d -> sum(q .* getindex.(topology.vertices, d)), 3)
largest(values) = Float64(maximum(abs, values))
energy(r) = r.electric_energy + r.magnetic_energy

# Edge integrals of a smooth field that vanishes on every tangential wall edge.
function smooth_edges(topology)
    bump(x) = x * (3 - x)
    across(e, k) = bump(middle(e, mod1(e.axis + k, 3)))
    return [across(e, 1) * across(e, 2) * extent(e, e.axis) for e in topology.edges]
end

@testset "The refined complex satisfies Stokes and Gauss exactly" begin
    topology = topology_of(PEC)
    (; vertices, edges, faces) = topology
    potential, circulation = mod.(7 .* eachindex(vertices), 11), mod.(5 .* eachindex(edges), 13)
    @test all(iszero, adaptive_yee_curl(topology, adaptive_yee_gradient(topology, potential)))
    @test all(iszero, adaptive_yee_divergence(topology, adaptive_yee_curl(topology, circulation)))
    # curl(-y, x, 0) = (0, 0, 2) and div(x, y, z) = 3
    rotation = [(-middle(e, 2), middle(e, 1), 0)[e.axis] * extent(e, e.axis) for e in edges]
    @test adaptive_yee_curl(topology, rotation) == [f.axis == 3 ? 2 * area(f) : 0 for f in faces]
    radial = [f.lower[f.axis] * area(f) for f in faces]
    @test adaptive_yee_divergence(topology, radial) == 3 * topology.cell_volumes
end

@testset "A uniform cavity follows the discrete dispersion relation" begin
    # Each step rounds the fields once. A port of this run has an error of 2.5 eps.
    dt, steps = 1 / 4, 16
    g = YeeGrid((3, 3, 3), (3.0, 3.0, 3.0))
    fields = YeeFields(g)
    fields.E[3] .= [sinpi((i - 1) / 3) * sinpi((j - 1) / 3) for i = 1:4, j = 1:4, k = 1:3]
    topology = topology_of(PEC, ())
    start = adaptive_yee_restrict(topology, g, fields)
    model = init!(AdaptiveMaxwellVacuum(topology), start.electric, start.magnetic)
    opening, theta = copy(model.electric), 2 * asin(dt * sqrt(2) * sinpi(1 / 6))
    defect(k) = step_maxwell!(model, dt).electric - cos(k * theta) * opening
    @test maximum([largest(defect(k)) for k = 1:steps]) <= 4 * steps * eps()
end

@testset "A refined corner keeps the cavity frequency second order" begin
    # The energy ratio of curl(e) and e is the squared frequency of the mode
    # sin(pi*x)*sin(pi*y), which is 2*pi^2. It must lie between the values of
    # the uniform coarse and fine grids. A port gives an error ratio of 4.8.
    uniform(n) = 8 * n^2 * sinpi(1 / 2n)^2 / pi^2
    defects = map((1, 2)) do k
        refined = vec([(0, Tuple(I)) for I in CartesianIndices((k, k, k))])
        mesh = CartesianAMRHierarchy((2k, 2k, 2k), (1.0, 1.0, 1.0), refined; periodic = PEC)
        topology = AdaptiveYeeTopology(mesh)
        wave(e) = sinpi(Float64(e.lower[1])) * sinpi(Float64(e.lower[2]))
        e = [e.axis == 3 ? wave(e) * Float64(extent(e, 3)) : 0.0 for e in topology.edges]
        r = diagnose(init!(AdaptiveMaxwellVacuum(topology), e, adaptive_yee_curl(topology, e)))
        squared = Float64(r.magnetic_energy / r.electric_energy) / pi^2
        @test uniform(2k) < squared < uniform(4k)
        2 - squared
    end
    @test defects[1] / defects[2] > 3.5
end

@testset "One refined step satisfies the weak wave equation" begin
    # With B = 0, e0'M*e1 = e0'M*e0 - (c*dt)^2/2*(C*e0)'N*(C*e0). Energies of
    # e0, e1 and e0+e1 supply each product. Only e1 and e0+e1 are rounded.
    topology = topology_of(PEC)
    e0 = smooth_edges(topology)
    curl = adaptive_yee_curl(topology, e0)
    for medium in ((;), (permittivity = (2, 3, 4), permeability = (1, 3 // 2, 2)))
        model = AdaptiveMaxwellVacuum(topology; c = 2, medium...)
        electric(e) = diagnose(init!(model, e, zero(curl))).electric_energy
        magnetic = diagnose(init!(model, zero(e0), curl)).magnetic_energy
        dt = exp2(floor(log2(maxwell_cfl(model))) - 1)
        before = electric(e0)
        @test_throws ArgumentError step_maxwell!(model, maxwell_cfl(model))
        e1 = exact(step_maxwell!(model, dt).electric)
        product = electric(e0 + e1) - electric(e1) - before
        @test product ≈ 2 * before - Q(dt)^2 * magnetic rtol = 32 * eps()
    end
end

const PATH = ((0.75, 1.5, 1.25), (1.25, 1.75, 1.5), (1.5, 1.25, 1.75))
const CHARGE = 1 / 2
function path_currents(coupling)
    paths = [AdaptiveYeeTrajectory(PATH[i], PATH[i+1], CHARGE) for i = 1:2]
    return [adaptive_yee_deposit_current(coupling, [path]) for path in paths]
end

@testset "A current across an interface closes charge and work" begin
    coupling = AdaptiveYeeCoupling(hierarchy(PEC, INNER))
    topology, currents = coupling.topology, path_currents(coupling)
    opened() = init!(AdaptiveMaxwellSourced(topology), currents[1].charge_before)
    model, grouped = opened(), opened()
    for (i, current) in enumerate(currents)
        before = diagnose(model)
        after = diagnose(step_maxwell!(model, STEP, current))
        @test moment(topology, after.charge) == CHARGE .* PATH[i+1]
        @test sum(after.charge) == CHARGE && gauss_holds(model)
        for d = 1:3
            travel = sum(along(topology, ntuple(==(d), 3)) .* current.impulse)
            @test travel == CHARGE * (PATH[i+1][d] - PATH[i][d])
        end
        terms = current.impulse .* (exact(before.electric) + exact(after.electric)) ./ 2
        bound = 64 * eps() * (after.modified_energy + sum(abs, terms))
        @test abs(after.last_current_work - sum(terms)) <= bound
        @test abs(after.modified_energy - before.modified_energy + sum(terms)) <= bound
    end
    stale = diagnose(model)
    @test_throws ArgumentError step_maxwell!(model, STEP, currents[1])
    @test same(diagnose(model), stale)

    step_maxwell!(grouped, 2 * STEP, currents)
    fields(r) = (r.electric, r.magnetic, r.charge, r.time, r.step)
    @test same(fields(diagnose(grouped)), fields(stale))
    mktempdir() do dir
        for (save, load!) in ((save_checkpoint, load_checkpoint!), (archive_run, load_archive!))
            path, restarted = joinpath(dir, "$(save).bin"), opened()
            save(path, grouped)
            load!(restarted, path)
            foreach(m -> step_maxwell!(m, STEP), (restarted, grouped))
            @test same(diagnose(restarted), diagnose(grouped))
        end
    end

    result = diagnose(regrid!(model, hierarchy(PEC)))
    @test result.mesh_work == result.modified_energy - stale.modified_energy
    @test sum(result.charge) == CHARGE && gauss_holds(step_maxwell!(model, STEP))
    @test moment(topology_of(PEC, ()), result.charge) == CHARGE .* PATH[3]
end

@testset "Gathered fields match uniform values and deposited work" begin
    coupling = AdaptiveYeeCoupling(hierarchy(PERIODIC, INNER))
    topology, uniform = coupling.topology, (3, -2, 5) .// 8
    b = [uniform[f.axis] * area(f) for f in topology.faces]
    path = AdaptiveYeeTrajectory((0.75, 1.5, 1.25), (3.25, 1.875, 0.5), CHARGE)
    for place in ((0.25, 2.5, 0.75), (1.125, 1.375, 1.75), path)
        @test adaptive_yee_gather_electric(coupling, along(topology, uniform), place) == uniform
        @test adaptive_yee_gather_magnetic(coupling, b, place) == uniform
    end
    # The path average does the same work as the deposited current, for any field.
    e = [Q(mod(5i, 13) - 6) // 8 for i in eachindex(topology.edges)]
    average = adaptive_yee_gather_electric(coupling, e, path)
    impulse = adaptive_yee_deposit_current(coupling, [path]).impulse
    @test sum(e .* impulse) == Q(CHARGE) * sum(average .* Q.((2.5, 0.375, -0.75)))
end

@testset "A uniform conductor halves a uniform field" begin
    # sigma*dt/(2*epsilon) = 1/3 gives the midpoint 3/4 and the end value 1/2.
    topology = topology_of(PERIODIC)
    model = AdaptiveMaxwellSourced(topology; permittivity = 2, conductivity = 128 // 3)
    opening = along(topology, (1, 0, 0))
    init!(model, opening, zeros(length(topology.faces)), zeros(length(topology.vertices)))
    result = diagnose(step_maxwell!(model, STEP))
    @test result.electric == opening / 2 && all(iszero, result.material_charge)
    @test result.last_joule_work == 81 // 4 && result.electric_energy == 27 // 4
end

@testset "Adaptation refines the leaf with the largest energy density" begin
    topology = topology_of(PEC, ())
    charge = [Int(v == (2, 2, 2)) for v in topology.vertices]
    model = init!(AdaptiveMaxwellSourced(topology), charge)
    opening, density = diagnose(model), adaptive_maxwell_leaf_energy_density(model)
    @test sum(density .* topology.cell_volumes) == opening.electric_energy
    # A port of the Gauss solve puts the largest density in the corner leaf.
    refine_threshold = sum(partialsort(density, 26:27)) / 2
    refined = diagnose(adapt!(model; refine_threshold, coarsen_threshold = 0, max_level = 1))
    @test refined.last_regrid.after_refinements == ((0, (3, 3, 3)),) && gauss_holds(model)
    # Removing the refinement restores the unique curl-free Gauss field.
    adapt!(model; refine_threshold = 2, coarsen_threshold = 1, max_level = 1)
    restored = diagnose(model)
    @test restored.regrid_count == 2 && restored.charge == charge
    @test largest(restored.electric - opening.electric) <= 64 * eps()
end

@testset "Multirate steps approach single-rate steps at second order" begin
    topology = topology_of(PEC)
    b, e = adaptive_yee_curl(topology, smooth_edges(topology)), zeros(length(topology.edges))
    gaps = map((1, 2)) do steps
        multirate = init!(AdaptiveMaxwellMultirate(topology; dt = STEP / steps), e, b)
        single = init!(AdaptiveMaxwellVacuum(topology), e, b)
        foreach(_ -> step_maxwell!(multirate), 1:steps)
        foreach(_ -> step_maxwell!(single, STEP / 2steps), 1:2steps)
        largest(diagnose(multirate).electric - single.electric)
    end
    # A port of both schemes gives a ratio of 4.004.
    @test 3.9 < gaps[1] / gaps[2] < 4.1
end

@testset "Partitioned and interrupted multirate steps equal a full step" begin
    coupling = AdaptiveYeeCoupling(hierarchy(PEC, INNER))
    topology, current = coupling.topology, first(path_currents(coupling))
    magnetic = adaptive_yee_curl(topology, smooth_edges(topology))
    function opened(; options...)
        model = AdaptiveMaxwellMultirate(topology; dt = STEP, sourced = true, options...)
        return init!(model, current.charge_before; magnetic)
    end
    balance(r) = r.initial_energy + r.splitting_work + r.rounding_work - r.total_current_work
    physical(m) = (r = diagnose(m); (r.electric, r.magnetic, r.charge, r.last_work, r.time))

    serial, split = opened(), opened(; partitions = 3)
    initial = physical(split)
    result = diagnose(step_maxwell!(serial, current))
    @test [band.substeps for band in result.level_intervals] == [1, 2]
    @test result.charge == current.charge_after && gauss_holds(serial)
    @test energy(result) == balance(result)

    advance_maxwell_subcycles!(split, 1, current)
    @test diagnose(split).pending == (completed = 1, remaining = 1)
    @test same(physical(split), initial)
    @test_throws ArgumentError step_maxwell!(split)
    restarted, archived = opened(; partitions = 3), opened(; partitions = 3)
    mktempdir() do dir
        path, archive = joinpath(dir, "pending.chk"), joinpath(dir, "pending.run")
        save_checkpoint(path, split)
        load_checkpoint!(restarted, path)
        archive_run(archive, split; rng_seed = 0)
        load_archive!(archived, archive)
    end
    # Restore replays the completed intervals, so it must reject any altered stage value.
    record = HybridPlasmaPIC._checkpoint_state(split)
    untouched = opened(; partitions = 3)
    @test HybridPlasmaPIC._validate_checkpoint_state(record, untouched) === nothing
    names = fieldnames(typeof(record.pending))
    for name in filter(!=(:transition), names)
        values = map(names) do field
            value = deepcopy(getfield(record.pending, field))
            field == name || return value
            value isa Vector || return value + 1
            value[end] += 1 // 1024
            return value
        end
        altered = merge(record, (pending = typeof(record.pending)(values...),))
        @test_throws ArgumentError HybridPlasmaPIC._validate_checkpoint_state(altered, untouched)
    end
    @test same(physical(untouched), initial) && !haskey(diagnose(untouched), :pending)
    abandoned = advance_maxwell_subcycles!(opened(; partitions = 3), 1, current)
    @test same(physical(discard_maxwell_subcycles!(abandoned)), initial)
    @test !haskey(diagnose(abandoned), :pending)
    @test same(physical(step_maxwell!(abandoned, current)), physical(serial))
    for model in (split, restarted, archived)
        @test same(physical(advance_maxwell_subcycles!(model)), physical(serial))
    end

    after = diagnose(regrid!(serial, hierarchy(PEC)))
    @test after.mesh_work == energy(after) - energy(result) && sum(after.charge) == CHARGE
    after = diagnose(step_maxwell!(serial))
    @test energy(after) == balance(after) + after.mesh_work && gauss_holds(serial)
end

@testset "Uniform fields give the midpoint ion orbit and the motional field" begin
    coupling = AdaptiveYeeCoupling(hierarchy(PERIODIC, INNER))
    topology = coupling.topology
    b = [f.axis == 3 ? area(f) : zero(Q) for f in topology.faces]
    e = along(topology, (0, 0, 1 // 4))
    # q*B*dt/(2m) = 1/4 gives the midpoint velocity (18, 4)/17 in the plane.
    ion = ((2.875, 1.25, 1.5), (1.0, 0.5, 0.25), 1.0, 1.0)
    limits = (position_atol = 2.0^-46, velocity_atol = 2.0^-46, max_iterations = 10)
    orbit = adaptive_yee_ion_orbit(coupling, e, b, ion..., 1 / 2; limits...)
    @test collect(orbit.velocity) ≈ [19 / 17, -1 / 34, 3 / 8] rtol = 8 * eps()
    @test collect(orbit.position) ≈ [9 / 17 - 1 / 8, 1.25 + 2 / 17, 1.65625] rtol = 8 * eps()
    @test orbit.winding == (1, 0, 0)
    impulse = adaptive_yee_deposit_current(coupling, [orbit.trajectory]).impulse
    @test sum(e .* impulse) == orbit.receipt.electric_work

    operator = AdaptiveYeeHallInduction(coupling.mesh)
    hall = adaptive_yee_hall_induction(operator, b, 2; ion_velocity = (1, 2, 3))
    @test all(iszero, hall.current) && all(iszero, hall.magnetic_rate)
    @test hall.electric == along(topology, (-2, 1, 0))
end

@testset "A resistive Hall midpoint step loses only Joule work" begin
    mesh = CartesianAMRHierarchy((2, 2, 2), (2.0, 2.0, 2.0), (); periodic = PERIODIC)
    operator = AdaptiveYeeHallInduction(mesh; resistivity = 1 // 8)
    b = adaptive_yee_curl(operator.topology, [(mod(5i, 7) - 3) // 16 for i = 1:24])
    limits = (atol = 1e-12, rtol = 0, max_iterations = 60)
    (; receipt) = adaptive_yee_hall_midpoint(operator, b, 1, 1 / 256; limits...)
    change = receipt.magnetic_energy_after - receipt.magnetic_energy_before
    # The residual is below 1e-12 per face, and the loss is about 1e-3.
    @test receipt.joule_work > 0 && abs(change / receipt.joule_work + 1) <= 1e-6
end
end
