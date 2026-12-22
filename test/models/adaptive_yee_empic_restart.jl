# Checkpoints and archives of the adaptive Yee particle model, one for each kind of record.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/adaptive_yee_empic.jl")

# Eight cells between two walls, or fifteen if the first one is divided.
const OPEN, UNIT, REST = (nothing, nothing), (1, 1), ((0, 0, 0), (0, 0, 0))
small(refinements = ()) = yee_mesh(refinements; periodic = PLATES)
# In each step, one particle meets a wall in the first cell and the other one stays inside.
swarms() = pair(((0.3, 0.7, 0.3), (-32, 4, 2)), ((1.2, 0.8, 0.2), (3, -8, 4)))
fresh(options; refinements = (), species = swarms()) =
    AdaptiveYeeEMPIC(coupling_of(small(refinements)), species; options...)
# Without a law for the walls, only one particle that stays inside.
species_for(options) =
    haskey(options, :particle_boundary) ? swarms() : [swarm(((0.3, 0.7, 0.3), (8, 4, 2)))]

const HOT = (
    particle_boundary = :thermal,
    wall_temperature = (((1, 2, 1), (2, 1, 1)), REST, REST),
    wall_seed = 3,
)
const MOVING = (((0, 1, 2), (0, 2, 1)), REST, REST)
const SHEATH = (law = :sheath, temperature = (1, 2, 1), wall_potential = 1)
const ROUGH = (law = :restitution, coefficient = 1 // 2, tangential = 1 // 2)
const SOURCE = (
    population = 2,
    axis = 1,
    side = :upper,
    flux = 1 / 2,
    weight = STEP,
    temperature = (1 / 4, 1 / 2, 1),
)
mixed(faces...; options...) =
    (; particle_boundary = :mixed, wall_laws = (faces, OPEN, OPEN), options...)
function opened(; options...)
    sources = (merge(SOURCE, (; options...)),)
    return (; particle_boundary = :open, thermal_inflow = (; seed = 5, sources))
end
knots(values...) = (; times = (0, 4STEP), values)

# Each kind of record with the version of its layout.
const RECORDS = (
    specular = (2, (; particle_boundary = :specular)),
    restitution = (
        4,
        (particle_boundary = :restitution, normal_restitution = ((1 // 2, 3 // 4), UNIT, UNIT)),
    ),
    thermal = (6, HOT),
    capture = (7, (; particle_boundary = :capture)),
    drifting = (8, (; HOT..., wall_velocity = MOVING)),
    open = (11, (; particle_boundary = :open)),
    inflow = (12, opened()),
    pulsed = (14, opened(; flux = knots(1, 0))),
    patched = (15, opened(; patch = ((0, 3), (1 / 4, 1)))),
    heated = (16, opened(; temperature = knots((1, 1, 1), (2, 1, 3)))),
    shifted = (17, opened(; drift = knots((1, 1), (2, 1)))),
    passive = (18, mixed(:specular, :specular)),
    sheath = (23, mixed(SHEATH, :specular; wall_seed = 3)),
    finite = (26, opened(; capacity = 3)),
    rough = (27, mixed(ROUGH, :specular; wall_velocity = (((0, 1, 2), (0, 0, 0)), REST, REST))),
)
one_step!(model) = step!(model, STEP)
two_steps!(model) = step!(model, 2STEP; substeps = 2)
# A change of the mesh between the coarse and the refined one.
turn!(model) = regrid!(model, small(isempty(model.coupling.mesh.refinements) ? CORNER : ()))
version(model) = H._checkpoint_state(model).schema_version

@testset "Restart, $name walls" for (name, (number, options)) in pairs(RECORDS)
    model = one_step!(fresh(options))
    @test version(model) == number
    check_restart(() -> fresh(options), one_step!)
    # The reflecting laws have separate layouts for groups of steps and for new meshes.
    restored = fresh(options)
    H._restore_checkpoint_state!(restored, H._checkpoint_state(two_steps!(model)))
    @test isempty(differences(saved_state(restored), saved_state(model)))
    foreach(two_steps!, (restored, model))
    @test isempty(differences(saved_state(restored), saved_state(model)))
end

@testset "Restart on a new mesh, $name" for (name, options, number) in (
    ("no walls", (;), 5),
    ("thermal", HOT, 6),
    ("open", RECORDS.inflow[2], 12),
    ("conducting", (; particle_boundary = :specular, conductivity = 2), 13),
)
    build() = fresh(options; species = species_for(options))
    name == "no walls" && check_restart(build, model -> turn!(one_step!(model)))
    check_restart(build, model -> turn!(two_steps!(model)))
    @test version(turn!(two_steps!(build()))) == number
end

@testset "Restart of selected and conducting collectors" begin
    lower = ((true, false), (false, false), (false, false))
    options = (; particle_boundary = :capture, collector_faces = lower)
    check_restart(() -> fresh(options), one_step!)
    record = H._checkpoint_state(one_step!(fresh((; options..., conductivity = 2))))
    @test (record.schema_version, record.state.schema_version) == (19, 13)
    both = ((false, true), lower[2:3]...)
    record = H._checkpoint_state(fresh((; options..., collector_faces = both)))
    message = "collector_faces policy differs"
    @test_throws message H._restore_checkpoint_state!(fresh(options), record)
end

two_rates(options) =
    fresh((; options..., multirate_dt = STEP); refinements = CORNER, species = species_for(options))
const TWO_RATES = (
    ("no walls", 20, (;)),
    ("specular", 21, RECORDS.specular[2]),
    ("thermal", 22, RECORDS.thermal[2]),
    ("sheath", 24, RECORDS.sheath[2]),
    ("rough", 28, RECORDS.rough[2]),
)
@testset "Restart with two rates, $name" for (name, number, options) in TWO_RATES
    build() = two_rates(options)
    @test version(build()) == number
    check_restart(build, one_step!)
    name in ("specular", "thermal") || continue
    check_restart(build, model -> turn!(one_step!(model)))
    # The mesh changes twice at one time, and then again after two steps.
    model = one_step!(one_step!(turn!(turn!(one_step!(build())))))
    @test version(model) == 25
    for _ = 1:2
        restored = build()
        H._restore_checkpoint_state!(restored, H._checkpoint_state(model))
        foreach(one_step!, (restored, model))
        @test isempty(differences(saved_state(restored), saved_state(model)))
        turn!(model)
    end
end

@testset "A record of another model" begin
    swapped = (((0, 2, 1), (0, 1, 2)), REST, REST)
    cold = (((1, 1, 1), (1, 1, 1)), REST, REST)
    bouncy = (; normal_restitution = ((1, 0), UNIT, UNIT))
    stronger = mixed(merge(SHEATH, (; wall_potential = 2)), :specular; wall_seed = 3)
    budget, seed = (; max_wall_contacts = 9), (; wall_seed = 4)
    for (message, name, change) in (
        ("missing required fields", :thermal, RECORDS.specular[2]),
        ("kind, schema or mover differs", :inflow, RECORDS.pulsed[2]),
        ("wall contact budget differs", :specular, budget),
        ("particle boundary differs", :restitution, budget),
        ("wall restitution coefficients differ", :restitution, bouncy),
        ("thermal wall configuration", :thermal, seed),
        ("thermal wall configuration", :thermal, (; wall_temperature = cold)),
        ("tangential wall velocity differs", :drifting, (; wall_velocity = swapped)),
        ("mixed wall law, seed", :sheath, seed),
        ("mixed wall law, seed", :sheath, stronger),
        ("inflow configuration", :inflow, opened(; tag = 1)),
        ("background density differs", :specular, (; background_density = 1)),
    )
        own = RECORDS[name][2]
        other = name == :thermal && change == RECORDS.specular[2] ? change : merge(own, change)
        record = H._checkpoint_state(fresh(other))
        @test_throws message H._restore_checkpoint_state!(fresh(own), record)
    end
end

@testset "Damaged records" begin
    capture, inflow = one_step!(fresh(RECORDS.capture[2])), one_step!(fresh(RECORDS.inflow[2]))
    grouped = two_steps!(fresh(RECORDS.thermal[2]))
    moved = turn!(one_step!(fresh(RECORDS.specular[2])))
    quick = one_step!(two_rates(RECORDS.specular[2]))
    half(x) = x / 2
    check_damage(
        capture,
        "charge differ" => put(half, :particles, 2, :x, 2),
        "population inventories differ" => put(raise, :capture, :counts, 1),
        "first exact PEC intersection" => put(half, :wall_events, 1, :parameter),
        "kinetic" => put(NaN, :last_kinetic_change),
    )
    check_damage(
        inflow,
        "count or ID phase differs" => put(raise, :emission, :last_id),
        "thermal count or carry differs" => put(raise, :thermal_schedule, 1, :count),
    )
    check_damage(
        grouped,
        "does not telescope" => put(raise, :last_subcycle, :kinetic_before),
        "differs from its published phase" => put(raise, :last_kinetic_change),
        "wall heat or impulse differs" => put(raise, :wall_ledger, :wall_contact_count),
    )
    check_damage(moved, "regrid field-energy receipt differs" => put(raise, :mesh_work))
    check_damage(
        quick,
        "cumulative field work differs" => put(raise, :initial_energy),
        "macro interval differs from replay" => put(raise, :latest, :intervals, 1, :current_work),
        "wall interval differs from replay" =>
            put(half, :latest, :wall_intervals, 1, :events, 1, :parameter),
    )
    turn!(quick)
    check_damage(quick, "cumulative mesh work differs" => put(raise, :mesh_work))
end

# Files of the versions 9 and 10 still load. In them, a launched particle always stays in the
# box during its first step.
@testset "Files of the older $name version" for (name, old, mover) in (
    (:open, 9, H._AEP_OPEN_MOVER_POLICY),
    (:inflow, 10, H._AEP_THERMAL_INFLOW_MOVER_POLICY),
)
    number, options = RECORDS[name]
    launch(speed) = (population = 1, position = (0, 1, 1 / 4), velocity = (speed, 0, 0), weight = 1)
    model = step!(fresh(options), STEP; emissions = (launch(2),))
    record = H._checkpoint_state(model)
    older(record) = merge(record, (; schema_version = old, mover))
    restored = H._restore_checkpoint_state!(fresh(options), older(record))
    @test version(restored) == number
    @test isempty(differences(saved_state(restored), saved_state(model)))
    renumbered = merge(record, (; schema_version = old))
    @test_throws "mover differs" H._restore_checkpoint_state!(fresh(options), renumbered)
    crossing = H._checkpoint_state(step!(fresh(options), STEP; emissions = (launch(200),)))
    message = "lacks a same-interval capture"
    @test_throws message H._restore_checkpoint_state!(fresh(options), older(crossing))
end
