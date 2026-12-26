# Fields with currents, conductors and changes of the mesh on a refined box. This file also
# covers `src/io/adaptive_maxwell_sourced_checkpoint.jl`.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/adaptive_maxwell.jl")

# The electric or magnetic energy that two fields share in one medium.
function shared_energy(topology, x, y; options...)
    model = AdaptiveMaxwellVacuum(topology; options...)
    electric = length(x) == length(topology.edges)
    other = zeros(length(electric ? topology.faces : topology.edges))
    function energy(v)
        r = diagnose(electric ? init!(model, v, other) : init!(model, other, v))
        return electric ? r.electric_energy : r.magnetic_energy
    end
    return energy(x + y) - energy(x) - energy(y)
end

@testset "Currents in $name" for (name, options) in (
    ("a diagonal medium", (permittivity = (2, 3, 4), permeability = (1, 3 // 2, 2))),
    ("uneven conductors", layered(box())),
)
    mesh = box()
    topology, currents = AdaptiveYeeTopology(mesh), currents_on(mesh)
    magnetic = adaptive_yee_curl(topology, smooth_edges(topology))
    build() = AdaptiveMaxwellSourced(topology; c = 2, options...)
    opened() = init!(build(), currents[1].charge_before; magnetic)
    model = opened()
    dt, states = safe_step(model), [diagnose(model)]
    # The first field has the given charge and no curl, which makes it unique.
    @test gauss_holds(states[1])
    @test largest(adaptive_yee_curl(topology, states[1].electric)) < 1e-14
    for current in currents
        push!(states, diagnose(step!(model, dt, current)))
    end

    # Ampere's law holds against any field that vanishes along the walls.
    a, b = states
    before, after = Q.(a.electric), Q.(b.electric)
    mean, impulse = (before + after) / 2, currents[1].impulse
    probe = smooth_edges(topology, (3, -1, 2)) .* [1 + mod(i, 3) for i in eachindex(topology.edges)]
    half = Q.(a.magnetic) - Q(dt) / 2 * adaptive_yee_curl(topology, before)
    (; permittivity, permeability) = options
    change = shared_energy(topology, probe, after - before; permittivity)
    ohmic(x, y) =
        haskey(options, :conductivity) ?
        Q(dt) * shared_energy(topology, x, y; permittivity = options.conductivity) : Q(0)
    curl = adaptive_yee_curl(topology, probe)
    turning = Q(dt) * shared_energy(topology, curl, half; c = 2, permeability)
    @test change + ohmic(probe, mean) + sum(probe .* impulse) ≈ turning rtol = 1e-12
    @test b.last_current_work ≈ ohmic(mean, mean) + sum(impulse .* mean) rtol = 1e-12
    if name == "uneven conductors"
        @test b.last_joule_work ≈ ohmic(mean, mean) rtol = 1e-12
        @test b.last_joule_work + b.last_prescribed_work == b.last_current_work
        @test b.charge == b.prescribed_charge + b.material_charge
        @test iszero(sum(b.material_charge)) && largest(b.material_charge) > 1e-3
        @test b.conductivity == options.conductivity
    end
    for (state, current) in zip(states[2:3], currents)
        @test get(state, :prescribed_charge, state.charge) == current.charge_after
        @test gauss_holds(state) && largest(state.magnetic_gauss) < 1e-13
    end
    c = states[3]
    lost = b.modified_energy - c.modified_energy
    @test lost == c.last_current_work - c.last_roundoff_work

    # A group of steps has the same end and adds up the work.
    grouped = diagnose(step!(opened(), 2dt, currents))
    names = (:electric, :magnetic, :charge, :time, :step, :last_dt, :last_current_work)
    @test isempty(differences(contents(grouped[names]), contents(c[names])))
    report = grouped.last_subcycle
    @test (report.start_time, report.start_step, report.duration, report.substeps) == (0, 0, 2dt, 2)
    @test report.current_work == b.last_current_work + c.last_current_work
    @test report.roundoff_work == b.last_roundoff_work + c.last_roundoff_work
    @test report.modified_after == c.modified_energy
    name == "uneven conductors" &&
        @test grouped.subcycle_joule_work == b.last_joule_work + c.last_joule_work
end

@testset "A uniform conductor halves a uniform field" begin
    # The step gives sigma*dt/(2*epsilon) = 1/3, the mean 3/4 and the end value 1/2.
    topology, dt = topology_of(; periodic = PERIODIC), 1 // 32
    model = AdaptiveMaxwellSourced(topology; permittivity = 2, conductivity = 128 // 3)
    opening = along(topology, (1, -2, 1))
    init!(model, opening, zeros(length(topology.faces)), zeros(length(topology.vertices)))
    result = diagnose(step_maxwell!(model, dt))
    @test result.electric == opening / 2 && all(iszero, result.material_charge)
    volume = prod(Q.(SIZE))
    @test result.last_joule_work == volume * dt * (128 // 3) * (3 // 4)^2 * 6
    @test result.electric_energy == volume * 2 * (1 // 2)^2 * 6 / 2

    # A neutral pair of charges in a periodic box.
    charge = [Int(i == 5) - Int(i == 12) for i in eachindex(topology.vertices)]
    @test gauss_holds(diagnose(init!(model, charge)))
    insulator = AdaptiveMaxwellSourced(topology; conductivity = 0)
    @test !haskey(diagnose(insulator), :conductivity)
end

# The flux through each face of the coarse box.
function coarse_flux(topology, b)
    within(f, g) = f.axis == g.axis && all(g.lower .<= f.lower) && all(f.upper .<= g.upper)
    parts(g) = findall(f -> within(f, g), topology.faces)
    return [sum(Q.(b[parts(g)])) for g in topology_of(()).faces]
end

@testset "A new mesh keeps charge, flux and media" begin
    fine, coarse, corner = box(), box(()), box(((0, (1, 1, 1)), (0, (2, 2, 2))))
    topology, currents = AdaptiveYeeTopology(fine), currents_on(fine)
    magnetic = adaptive_yee_curl(topology, smooth_edges(topology))
    model = AdaptiveMaxwellSourced(topology; c = 2, layered(fine)...)
    init!(model, currents[1].charge_before; magnetic)
    # The step also fits the finer mesh.
    dt = safe_step(model) / 2
    old = diagnose(step!(model, dt, currents[1]))
    work = Q(0)
    for (count, mesh) in enumerate((coarse, corner))
        @test regrid!(model, mesh) === model
        new, target = diagnose(model), AdaptiveYeeTopology(mesh)
        work += new.modified_energy - old.modified_energy
        @test new.mesh_work == work && new.regrid_count == count
        @test new.last_regrid.after_refinements == mesh.refinements
        media = layered(mesh)
        @test new.constitutive == (; media.permittivity, media.permeability)
        @test new.conductivity == media.conductivity
        @test sum(new.prescribed_charge) == CHARGE && iszero(sum(new.material_charge))
        @test moment(target, new.prescribed_charge) == CHARGE .* Q.(PLACES[2])
        @test gauss_holds(new) && largest(new.magnetic_gauss) < 1e-13
        flux_change = coarse_flux(target, new.magnetic) - coarse_flux(topology, old.magnetic)
        @test largest(flux_change) < 1e-13
        turned = adaptive_yee_curl(target, new.electric), adaptive_yee_curl(topology, old.electric)
        @test largest(coarse_flux(target, turned[1]) - coarse_flux(topology, turned[2])) < 1e-13
        kept = (:time, :step, :last_dt, :last_joule_work, :last_current_work)
        @test new[kept] == old[kept]
        old, topology = new, target
    end
    regrid!(model, corner)
    @test diagnose(model).regrid_count == 2
    after = diagnose(step!(model, dt))
    @test gauss_holds(after) && after.mesh_work == work
    lost = old.modified_energy - after.modified_energy
    @test lost == after.last_current_work - after.last_roundoff_work
end

@testset "Uniform fields do not notice a new mesh" begin
    topology = topology_of(; periodic = PERIODIC)
    e, b = (1 // 2, -3 // 4, 5 // 4), (2, 1, -1 // 2)
    model = AdaptiveMaxwellSourced(topology; permittivity = (2, 3, 4))
    init!(model, along(topology, e), flux(topology, x -> b), zeros(length(topology.vertices)))
    for refinements in ((), INNER)
        target = topology_of(refinements; periodic = PERIODIC)
        result = diagnose(regrid!(model, box(refinements; periodic = PERIODIC)))
        @test result.electric == along(target, e)
        @test result.magnetic == flux(target, x -> b)
        @test iszero(result.mesh_work)
    end
    empty = diagnose(regrid!(AdaptiveMaxwellSourced(topology_of(())), box()))
    @test empty.regrid_count == 1
    @test all(iszero, empty.electric) && all(iszero, empty.magnetic) && iszero(empty.mesh_work)
end

@testset "Adaptation follows the energy density" begin
    # The flux circles mainly around the lower edge at (1, 1/2).
    topology = AdaptiveYeeTopology(CartesianAMRHierarchy((3, 3, 2), SIZE; periodic = PEC))
    strength = Dict((1, 1 / 2) => 1, (2, 1 / 2) => 1 / 8, (1, 1) => 1 / 4)
    current(e) = e.axis == 3 ? get(strength, e.lower[1:2], 0) / (1 + e.lower[3]) : 0.0
    edges = Float64.(map(current, topology.edges))
    charge, magnetic = zeros(length(topology.vertices)), adaptive_yee_curl(topology, edges)
    model = init!(AdaptiveMaxwellSourced(topology), charge; magnetic)
    opening, density = diagnose(model), adaptive_maxwell_leaf_energy_density(model)
    energy = opening.electric_energy + opening.magnetic_energy
    @test sum(density .* topology.cell_volumes) == energy
    refine_threshold = Float64(sum(partialsort(density, 17:18)) / 2)
    limits = (; refine_threshold, coarsen_threshold = 0, max_level = 1)
    near = [topology.addresses[argmax(density)]]
    for buffer = 0:1
        buffer == 1 && init!(model, charge; magnetic)
        close(a) = all(abs.(a[2] .- near[1][2]) .<= buffer)
        refined = diagnose(adapt!(model; limits..., buffer, max_leaves = 18 + 7 * 18))
        divided = Tuple(sort(filter(close, topology.addresses)))
        @test refined.last_regrid.after_refinements == divided
        buffer == 1 && continue
        # Without the refinement the old flux comes back.
        adapt!(model; refine_threshold = 1e3, coarsen_threshold = 1e2, max_level = 1)
        restored = diagnose(model)
        @test restored.regrid_count == 2
        @test largest(restored.magnetic - opening.magnetic) <= 64 * eps()
    end
    model = init!(AdaptiveMaxwellSourced(topology), charge; magnetic)
    adapt!(model; refine_threshold = 1e3, coarsen_threshold = 1e2, max_level = 1)
    @test !haskey(diagnose(model), :regrid_count)

    fine = topology_of()
    for options in ((;), (permittivity = (2, 3, 4), permeability = (1, 3 // 2, 2)))
        charge = [Int(v == (1, 1, 3 / 4)) for v in fine.vertices]
        magnetic = adaptive_yee_curl(fine, smooth_edges(fine))
        refined = init!(AdaptiveMaxwellSourced(fine; options...), charge; magnetic)
        r = diagnose(refined)
        density = adaptive_maxwell_leaf_energy_density(refined)
        @test sum(density .* fine.cell_volumes) == r.electric_energy + r.magnetic_energy
    end

    # A block whose parts differ stays refined.
    uneven = AdaptiveMaxwellSourced(fine; permittivity = eachindex(fine.addresses))
    adapt!(uneven; refine_threshold = 1, coarsen_threshold = 1 / 2, max_level = 1)
    @test !haskey(diagnose(uneven), :regrid_count)

    adapt(; options...) = () -> adapt!(model; limits..., options...)
    for (message, operation) in (
        "refine threshold must be finite and non-negative" => adapt(refine_threshold = -1),
        "coarsen threshold must be finite and non-negative" => adapt(coarsen_threshold = -1),
        "nonzero thresholds must survive" => adapt(coarsen_threshold = 1 // big(2)^1200),
        "must be below the refine threshold" => adapt(coarsen_threshold = refine_threshold),
        "level or buffer is outside the admitted range" => adapt(max_level = -1),
        "level or buffer is outside the admitted range" => adapt(buffer = -1),
        "must cover the base mesh" => adapt(max_leaves = 17),
        "proposal exceeds its leaf budget" => adapt(refine_threshold = 1e-6, max_leaves = 30),
        "buffer alone exceeds its leaf budget" => adapt(max_leaves = 30, buffer = 1),
    )
        check_rejected(operation, message, model)
    end
end

# The records of a plain and a conducting model, after one step, a group of steps and a new mesh.
const MEDIA = (plain = (;), conducting = layered(yee_mesh(CORNER)))
function started(options)
    mesh = yee_mesh(CORNER)
    model = AdaptiveMaxwellSourced(AdaptiveYeeTopology(mesh); options...)
    return init!(model, current_on_small(mesh).charge_before)
end
const STEP = 1 / 64
still(model, charge) =
    AdaptiveYeeCurrent(model._field.topology, charge, charge, zeros(length(model._field.electric)))
pair_of_steps!(model) = step!(model, 2STEP, fill(still(model, model._charge), 2))
on_fine(model) = length(model._field.topology.addresses) == 15
turn!(model) = regrid!(model, yee_mesh(on_fine(model) ? () : CORNER))

@testset "Restart of a $name model" for (name, options) in pairs(MEDIA)
    one_step!(model) = step!(model, STEP)
    build() = started(options)
    foreach(advance! -> check_restart(build, advance!), (one_step!, pair_of_steps!))
    check_reload(build, turn!(pair_of_steps!(build())), pair_of_steps!)
end

@testset "Damaged records" begin
    plain, conducting = started.(values(MEDIA))
    check_damage(plain, "inconsistent with its phase" => put(raise, :last_current_work))
    step!(plain, STEP)
    check_damage(
        plain,
        "kind, schema or keys differ" => put(:other, :integrator),
        "clock differs from its fixed-step replay" => put(raise, :field, :step),
        "requires exact cochains" => put(x -> Float64.(x), :charge),
    )
    pair_of_steps!(plain)
    # Keep the energy balance exact despite replacing the opening energy by -1.
    report = diagnose(plain).last_subcycle
    shifted = report.roundoff_work + report.modified_before + 1
    negative = put(Q(-1), :last_subcycle, :modified_before)
    balanced = put(shifted, :last_subcycle, :roundoff_work) ∘ negative
    check_damage(
        plain,
        "subcycle policy differs" => put(:other, :subcycle_policy),
        "inconsistent duration or count" => put(raise, :last_subcycle, :substeps),
        "differs from its inner clock" => put(raise, :last_subcycle, :start_time),
        "inconsistent energy balance" => put(raise, :last_subcycle, :current_work),
        "inconsistent energy balance" => balanced,
    )
    works = (:material, :subcycle_work)
    check_damage(conducting, "initial material phase must be empty" => put([Q(1)], works...))
    step!(conducting, STEP)
    check_damage(
        conducting,
        "material checkpoint policy differs" => put(:other, :material_policy),
        "conductivity differs" => put(raise, :material, :conductivity, 1),
        "charge must be neutral" => put(raise, :material, :charge, 1),
        "record types differ" => put(x -> Float64.(x), :material, :charge),
        "Joule work is missing" => put(nothing, :material, :last_step),
        "requires a grouped step" => put([Q(1)], works...),
        "preceding charge differs" => put(raise, :material, :last_step, :charge_before, 1),
        "failed exact last-step replay" => put(raise, :material, :last_step, :joule_work),
        "violates sourced bulk Gauss" => put(x -> 2x, :material, :last_step, :electric_before),
    )
    pair_of_steps!(conducting)
    check_damage(conducting, "subcycle work differs" => put(x -> x[2:2], works...))

    turn!(plain)
    check_damage(
        plain,
        "policy or work differs" => put(0, :regrid_count),
        "requires a fixed physical checkpoint" => put(4, :physical, :schema_version),
        "domain or leaf addresses differ" => put(Float32, :physical, :field, :T),
        "requires a canonical changed mesh" => put(2, :regrid_count) ∘ put(x -> x[[1, 1]], :meshes),
        "does not match exact transfer replay" => put(raise, :last_regrid, :field_after),
        "does not match the current fields" => put(raise, :mesh_work),
    )
    step!(plain, STEP)
    check_damage(
        plain,
        "report differs from the current mesh" => put(CORNER, :last_regrid, :after_refinements),
        "history differs from its phase" => put(raise, :last_regrid, :time),
        "mesh work differs from its only regrid" => put(raise, :mesh_work),
    )
    early = turn!(started(MEDIA.plain))
    check_damage(early, "history differs from its phase" => put(raise, :regrid_count))
    check_reload(() -> started(MEDIA.plain), early, pair_of_steps!)
end

@testset "Invalid models, currents and meshes" begin
    mesh = box()
    topology, currents = AdaptiveYeeTopology(mesh), currents_on(mesh)
    build(; options...) = () -> AdaptiveMaxwellSourced(topology; options...)
    neutral = AdaptiveMaxwellSourced(topology_of(; periodic = PERIODIC))
    charged = [Int(i == 1) for i in eachindex(neutral._charge)]
    check_inputs(
        "conductivity must be nonnegative" => build(conductivity = -1),
        "require zero conductivity" => build(conductivity = 1, permittivity = (1, 2, 3)),
        "requires exact total neutrality" => () -> init!(neutral, charged),
    )
    model = init!(AdaptiveMaxwellSourced(topology), currents[1].charge_before)
    foreign = currents_on(box(()))[1]
    ends = adaptive_yee_curl(topology, smooth_edges(topology))
    for (message, operation) in (
        "belongs to a different topology" => () -> step!(model, STEP, foreign),
        "starts at a different nodal charge" => () -> step!(model, STEP, currents[2]),
        "starts at a different nodal charge" => () -> step!(model, 2STEP, currents[[1, 1]]),
        "zero duration cannot apply a nonzero" => () -> step!(model, 0, currents[1]),
        "requires at least two segments" => () -> step!(model, STEP, currents[1:1]),
        "must split into exact positive" => () -> step!(model, STEP, currents[[1, 2, 2]]),
        "exceeds the strict stability bound" => () -> step!(model, maxwell_cfl(model)),
        "PEC requires zero tangential E" =>
            () -> init!(model, currents[1].charge_before; magnetic = ends .+ 1),
        "must preserve domain" => () -> regrid!(model, box(; periodic = PERIODIC)),
    )
        check_rejected(operation, message, model)
    end
    @test step!(model, 0) === model

    uneven = AdaptiveMaxwellSourced(topology; permeability = eachindex(topology.addresses))
    message = "would merge distinct material regions"
    check_rejected(() -> regrid!(uneven, box(())), message, uneven)
    # A charge in the middle of a cell face would reach the edges of the box, and one in the middle
    # of the last cell would reach the upper walls.
    message = "would move charge across PEC wall strata"
    for (cell, place) in (((1, 1, 1), (0, 1 / 4, 3 / 8)), ((3, 3, 3), (5 / 2, 5 / 4, 15 / 8)))
        corner = topology_of(((0, cell),))
        grounded = init!(AdaptiveMaxwellSourced(corner), [Int(v == place) for v in corner.vertices])
        check_rejected(() -> regrid!(grounded, box(())), message, grounded)
    end

    model._busy[] = true
    for operation in (
        () -> init!(model, model._charge),
        () -> init!(model, model._field.electric, model._field.magnetic, model._charge),
        () -> step!(model, STEP),
        () -> step!(model, 2STEP, currents),
        () -> maxwell_cfl(model),
        () -> diagnose(model),
        () -> regrid!(model, mesh),
        () -> adapt!(model; refine_threshold = 1, coarsen_threshold = 0, max_level = 1),
        () -> adaptive_maxwell_leaf_energy_density(model),
        () -> H._checkpoint_state(model),
        () -> load_checkpoint!(model, "none"),
    )
        @test_throws "already has an active operation" operation()
    end
end
