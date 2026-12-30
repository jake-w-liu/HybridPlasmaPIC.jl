# Particles and fields that advance together on adaptive Yee meshes. The walls, the open faces
# and the restarts of this model have their own files.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
using LinearAlgebra: cross, dot, norm
include("support/adaptive_yee_empic.jl")

const MEDIA = (("vacuum", _ -> (;)), ("layers", layered))

@testset "A marker follows the Boris path, macro step = $long_step" for long_step in (nothing, STEP)
    # The marker has no weight, so that the fields stay as they are. Two rates keep a uniform
    # magnetic field exactly only on a mesh with one level.
    E, B, rate = [3.0, 1.0, -2.0], [3.0, -4.0, 12.0], -4.0
    axis = B / 13
    drift = cross(E, B) / 169
    along_axis, across = 5.0, cross(axis, [8.0, 0.0, 0.0])
    x, v = [2.9, 1.4, 1.1], drift + along_axis * axis + across
    refinements = long_step === nothing ? INNER : ()
    topology = topology_of(refinements; periodic = PERIODIC)
    model = empic(
        [swarm((x, v); q = -2, m = 1 / 2, weight = 0)];
        refinements,
        periodic = PERIODIC,
        electric = along(topology, E),
        magnetic = flux(topology, _ -> B),
        multirate_dt = long_step,
    )
    # In the frame of the drift, each half step turns the velocity by the same angle.
    turned(k) = cos(k * angle) * across - sin(k * angle) * cross(axis, across)
    speed(k) = drift + (along_axis + rate * dot(E, axis) * k * STEP / 2) * axis + turned(k)
    angle = 2atan(rate * 13 * STEP / 4)
    for _ = 1:4
        step!(model, STEP)
    end
    ps = only(adaptive_yee_particles(model))
    @test collect(only.(ps.v)) ≈ speed(8) rtol = 1e-13
    path = x + STEP * sum(k -> speed(2k - 1), 1:4)
    @test collect(only.(ps.x)) ≈ mod.(path, SIZE) rtol = 1e-13
    @test diagnose(model).electric == along(topology, E)
end

@testset "A material diagnostic owns its profiles" begin
    for permittivity in (2, (2, 3, 4))
        model = empic(pair(); multirate_dt = STEP / 16, permittivity, permeability = 3)
        observed = diagnose(model).constitutive
        expected = deepcopy(observed)
        observed.permittivity[1] = 2 .* observed.permittivity[1]
        observed.permeability[1] *= 2
        @test diagnose(model).constitutive == expected
    end
end

@testset "A marker falls freely with two rates" begin
    E, x, v = [3, 1, -2], [0.9, 0.7, 1.1], [16, -8, 4]
    electric = along(topology_of(; periodic = PERIODIC), E)
    species = [swarm((x, v); q = -2, m = 1 / 2, weight = 0)]
    periodic = PERIODIC
    model = empic(species; refinements = INNER, periodic, electric, multirate_dt = STEP)
    foreach(_ -> step!(model, STEP), 1:4)
    ps, t = only(adaptive_yee_particles(model)), 4STEP
    @test diagnose(model).finest_step == 8
    @test collect(only.(ps.v)) ≈ v - 4 * E * t rtol = 1e-13
    @test collect(only.(ps.x)) ≈ x + v * t - 2 * E * t^2 rtol = 1e-13
end

@testset "Particles keep charge and current consistent, $name" for (name, refinements, medium) in (
    ("vacuum", INNER, mesh -> (;)),
    ("conducting layers", INNER, layered),
    ("diagonal medium", (), mesh -> (permittivity = (2, 3 // 2, 1), permeability = (1, 3 // 2, 2))),
)
    model = empic(pair(); refinements, medium(box(refinements; periodic = PLATES))...)
    dt = min(STEP, safe_step(model))
    foreach(_ -> check_step(model, dt), 1:2)
    r = diagnose(model)
    @test (r.time, r.step) == (2dt, 2)
    if name == "conducting layers"
        @test r.last_joule_work > 0 && iszero(sum(r.material_charge))
        @test any(!iszero, material_moment(model))
    end
end

@testset "A path crosses all periodic seams over a neutral background" begin
    x, v = (2.9, 1.4, 2.2), (16, 12, 16)
    density = 1 // 2 / prod(Q.(SIZE))
    model = empic(
        [swarm((x, v); q = -1 / 2, m = 1024, weight = 1)];
        refinements = ((0, (1, 1, 1)),),
        periodic = PERIODIC,
        background_density = density,
    )
    @test iszero(sum(diagnose(model).charge))
    foreach(_ -> check_step(model; wraps = true), 1:2)
    # The field of the particle itself hardly changes the path of its large mass.
    ps = only(adaptive_yee_particles(model))
    @test collect(only.(ps.x)) ≈ collect(mod.(x .+ v ./ 32, SIZE)) atol = 1e-5
    @test_throws "exact total neutrality" empic([swarm((x, v))]; periodic = PERIODIC)
end

@testset "Reversed motion leads back, $name" for (name, species, options) in (
    ("one step at a time", pair(), (;)),
    ("two rates", pair(), (multirate_dt = STEP,)),
    ("with walls", pair(((2.9, 0.62, 0.86), (16, 4, -8))), (particle_boundary = :specular,)),
)
    model = empic(species; refinements = INNER, options...)
    start = diagnose(model)
    foreach(_ -> step!(model, STEP), 1:2)
    for ps in model._particles, v in ps.v
        v .= .-v
    end
    model._sourced._field.magnetic .*= -1
    foreach(_ -> step!(model, STEP), 1:2)
    for (a, b) in zip(adaptive_yee_particles(model), species), d = 1:3
        @test a.x[d] ≈ b.x[d] rtol = 1e-13
        @test a.v[d] ≈ -b.v[d] rtol = 1e-13
    end
    finish = diagnose(model)
    @test largest(finish.electric - start.electric) < 1e-14
    @test largest(finish.magnetic) < 1e-14
end

@testset "A group of steps equals single steps, $name" for (name, medium) in MEDIA
    options = medium(box(; periodic = PLATES))
    single, group = (empic(pair(); refinements = INNER, options...) for _ = 1:2)
    steps = map(_ -> diagnose(step!(single, STEP)), 1:3)
    step!(group, 3STEP; substeps = 3)
    @test agree(single, group)
    r = diagnose(group)
    @test (r.time, r.step, r.last_dt) == (3STEP, 3, STEP)
    @test r.last_subcycle.field.current_work == sum(s -> s.last_current_work, steps)
    @test r.last_subcycle.field.roundoff_work == sum(s -> s.last_roundoff_work, steps)
    @test r.last_subcycle.kinetic_before == kinetic(pair())
    @test r.last_subcycle.kinetic_after == r.kinetic_energy == last(steps).kinetic_energy
    if name == "layers"
        @test r.subcycle_joule_work_by_interval == map(s -> s.last_joule_work, steps)
        current = sum(s -> s.last_particle_current_work, steps)
        @test r.subcycle_particle_current_work == current
    end
end

@testset "A new mesh keeps particles, charge and energy, $name" for (name, medium) in MEDIA
    model = empic(pair(); medium(box(()))...)
    step!(model, 2STEP; substeps = 2)
    work = 0
    for (count, refinements) in enumerate((INNER, ()))
        old, topology = diagnose(model), model.coupling.topology
        particles = contents(adaptive_yee_particles(model))
        @test regrid!(model, box(refinements; periodic = PLATES)) === model
        new = diagnose(model)
        work += new.modified_energy - old.modified_energy
        @test (new.regrid_count, new.mesh_work, new.time) == (count, work, old.time)
        @test isempty(differences(contents(adaptive_yee_particles(model)), particles))
        @test moment(model.coupling.topology, new.charge) == moment(topology, old.charge)
        @test sum(new.charge) == sum(old.charge)
        check_step(model)
    end
    @test regrid!(model, box((); periodic = PLATES)) === model
    @test diagnose(model).regrid_count == 2
end

@testset "The mesh follows the oscillation of the fields" begin
    # c*B has the value 1/2 in the cells along one edge of the box and vanishes in all others.
    mesh = CartesianAMRHierarchy((2, 3, 3), (2.0, 1.5, 2.25); periodic = (true, false, false))
    coupling = AdaptiveYeeCoupling(mesh)
    inside(x) = x[2] < 1 / 2 && x[3] < 3 / 4
    magnetic = flux(coupling.topology, x -> (inside(x) ? 1 / 4 : 0, 0, 0))
    species = [swarm(((0.3, 0.8, 1.1), (0, 0, 0)); weight = 0)]
    model = AdaptiveYeeEMPIC(coupling, species; c = 2, magnetic)
    limits = (coarsen_threshold = 1 / 8, max_level = 1)
    adapt!(model; refine_threshold = 1 // 2, limits...)
    @test isempty(model.coupling.mesh.refinements)
    check_rejected("leaf budget", model) do
        adapt!(model; refine_threshold = 3 / 8, limits..., max_leaves = 6 * 8 + 12 - 1)
    end
    # The cells next to the marked ones see the same range of values.
    adapt!(model; refine_threshold = 3 / 8, limits..., max_leaves = 6 * 8 + 12)
    marked = [(0, (i, j, k)) for i = 1:2 for (j, k) in ((1, 1), (1, 2), (2, 1))]
    @test collect(model.coupling.mesh.refinements) == marked
    adapt!(model; refine_threshold = 3 / 8, limits...)
    @test diagnose(model).regrid_count == 1
    init!(model, species)
    adapt!(model; refine_threshold = 3 / 8, limits...)
    @test isempty(model.coupling.mesh.refinements)

    # A uniform electric field has no oscillation, whatever its strength.
    electric = along(topology_of(; periodic = PLATES), (1000, 0, 0))
    model = empic(species; refinements = INNER, electric)
    adapt!(model; refine_threshold = 0, coarsen_threshold = 0, max_level = 1)
    @test isempty(model.coupling.mesh.refinements)
    @test diagnose(model).electric == along(topology_of((); periodic = PLATES), (1000, 0, 0))

    # Without a field both levels of a nested mesh go at once.
    nested = ((0, (1, 1, 1)), (1, (1, 1, 1)))
    model = empic(species; refinements = nested, periodic = PEC)
    adapt!(model; refine_threshold = 0, coarsen_threshold = 0, max_level = 2)
    @test isempty(model.coupling.mesh.refinements)
end

@testset "A refused call leaves the model as it is" begin
    model = empic(pair())
    step!(model, STEP)
    levels = (; refine_threshold = 1, coarsen_threshold = 0, max_level = 1)
    others = (
        CartesianAMRHierarchy((3, 3, 3), (3.0, 1.5, 2.0); periodic = PLATES),
        CartesianAMRHierarchy((3, 3, 2), SIZE; periodic = PLATES),
        box((); periodic = EDGES),
    )
    for (message, operation) in (
        "positive Int" => () -> step!(model, STEP; substeps = 0),
        "exact positive represented intervals" => () -> step!(model, STEP; substeps = 3),
        "fixed represented duration" => () -> step!(model, STEP / 2),
        "require particle_boundary=:open" => () -> step!(model, STEP; emissions = ()),
        ("must preserve base/domain" => () -> regrid!(model, mesh) for mesh in others)...,
        "thresholds must be finite" => () -> adapt!(model; levels..., refine_threshold = Inf),
        "separate nonnegative" => () -> adapt!(model; levels..., coarsen_threshold = 1),
        "supported Int bounds" => () -> adapt!(model; levels..., buffer = -1),
        "leaf budget cannot fit" => () -> adapt!(model; levels..., max_leaves = 26),
    )
        check_rejected(operation, message, model)
    end
    regrid!(model, box(; periodic = PLATES))
    check_rejected("below the current deepest leaf", model) do
        adapt!(model; levels..., max_level = 0)
    end
    @test step!(model, 0) === model && diagnose(model).step == 1

    # A path may not touch a wall, unless the walls have a law.
    model = empic([swarm(((2.5, 0.6, 0.8), (32, 0, 0)); q = 0)])
    check_rejected(() -> step!(model, STEP), "touches or crosses a PEC wall", model)

    path = tempname()
    model._busy[] = true
    for operation in (
        () -> step!(model, STEP),
        () -> init!(model, pair()),
        () -> regrid!(model, box()),
        () -> adapt!(model; levels...),
        () -> maxwell_cfl(model),
        () -> diagnose(model),
        () -> adaptive_yee_particles(model),
        () -> H._checkpoint_state(model),
        () -> H._restore_checkpoint_state!(model, nothing),
        () -> save_checkpoint(path, model),
        () -> load_checkpoint!(model, path),
        () -> archive_run(path, model; rng_seed = 1),
        () -> load_archive!(model, path),
    )
        @test_throws "already has an active operation" operation()
    end
end

@testset "Invalid input" begin
    good = ((1.4, 0.6, 0.8), (1, 1, 1))
    build(species = pair(); options...) = empic(species; options...)
    many = ones(length(topology_of((); periodic = PLATES).edges))
    same = swarm(good)
    same.v = (same.v[1], same.v[1], same.v[3])
    unit = ((1, 1, 1), (1, 1, 1))
    check_inputs(
        "background density must be finite" => () -> build(; background_density = Inf),
        "unsupported adaptive EMPIC" => () -> build(; particle_boundary = :lossy),
        "budget must be a nonnegative Int" => () -> build(; max_wall_contacts = -1),
        "requires a PEC face" => () -> build(; periodic = PERIODIC, particle_boundary = :capture),
        "violates bulk Gauss" => () -> build(; electric = many),
        "ordinary 3D particle vectors" => () -> build([ParticleSet{3,Float32}(1; q = 1, m = 1)]),
        "velocity must be finite" => () -> build([swarm((good[1], (1, NaN, 1)))]),
        "weights must be finite and nonnegative" => () -> build([swarm(good; weight = -1)]),
        "position must be finite" => () -> build([swarm(((1, Inf, 1), good[2]))]),
        "outside its admitted physical box" => () -> build([swarm(((3, 0.6, 0.8), good[2]))]),
        "canonical periodic coordinates" =>
            () -> build([swarm(((1, 1.5, 0.8), good[2]))]; particle_boundary = :specular),
        "must not alias" => () -> build([same]),
        "zero conductivity" => () -> build(; multirate_dt = STEP, conductivity = 1),
        "closed reflecting boundaries" =>
            () -> build(; multirate_dt = STEP, particle_boundary = :open),
        "max_multirate_substeps" => () -> build(; multirate_dt = STEP, max_multirate_substeps = 0),
        "below CFL" => () -> build(; multirate_dt = 1),
    )
end
