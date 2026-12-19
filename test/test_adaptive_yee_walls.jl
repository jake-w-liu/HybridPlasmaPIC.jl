module TestAdaptiveYeeWalls
using HybridPlasmaPIC, Test
include("adaptive_yee_oracle.jl")
using .AdaptiveYeeOracle:
    Q,
    DT,
    PLATES,
    EDGES,
    REFINED,
    displacement,
    gauss_holds,
    hierarchy,
    kinetic,
    markers,
    moment,
    near,
    nodal_charge,
    position,
    same,
    state

const NONE = ((0, 0, 0), (0, 0, 0))

model_with(species, periodic; refinements = (), options...) =
    AdaptiveYeeEMPIC(AdaptiveYeeCoupling(hierarchy(periodic, refinements)), species; options...)

# One closed step. Reflection moves no charge through a plate, so charge and
# current follow from the end positions alone.
function check_charged_step(model)
    before = adaptive_yee_particles(model)
    displaced, scale = displacement(model)
    step!(model, DT)
    after = adaptive_yee_particles(model)
    total, first_moment, shift = zero(Q), (zero(Q), zero(Q), zero(Q)), zero(Q)
    for (a, b) in zip(before, after), p in eachindex(b.weight)
        x = position(b, p)
        total += Q(b.q) * Q(b.weight[p])
        first_moment = map(+, first_moment, moment(b.q, b.weight[p], x))
        shift += Q(b.q) * Q(b.weight[p]) * (x[1] - position(a, p)[1])
    end
    @test nodal_charge(model) == (total, first_moment)
    @test gauss_holds(model)
    updated, updated_scale = displacement(model)
    @test abs(updated - displaced + shift) <= 64 * eps() * (scale + updated_scale)
    change = adaptive_maxwell_diagnostics(model).last_kinetic_change
    @test change == kinetic(after) - kinetic(before)
    return nothing
end

# The ion hits the lower plate and the electron the upper one in the first step.
charged() = [
    markers(1, 1.0, 4.0, (0.25, 1.375, 1.125), (-32.0, 0.5, 0.125); first_id = 1),
    markers(1, -0.5, 1.0, (2.5, 1.25, 1.5), (64.0, -0.25, 0.75); first_id = 2),
]

@testset "Wall laws keep charge and current" begin
    temperature = (((1, 2, 1), (2, 1, 1)), NONE, NONE)
    open = (nothing, nothing)
    mixed = (((law = :thermal, temperature = (1, 2, 1)), :specular), open, open)
    laws = (
        (particle_boundary = :specular,),
        (particle_boundary = :restitution, normal_restitution = ((1 // 2, 1 // 3), (1, 1), (1, 1))),
        (particle_boundary = :thermal, wall_temperature = temperature, wall_seed = 17),
        (particle_boundary = :mixed, wall_laws = mixed, wall_seed = 17),
    )
    for options in laws
        model = model_with(charged(), PLATES; options...)
        check_charged_step(model)
        @test adaptive_maxwell_diagnostics(model).wall_contact_count == 2
        check_charged_step(model)
    end
end

@testset "Regridding keeps particles, charge and the energy ledger" begin
    model = model_with(charged(), PLATES; particle_boundary = :specular)
    step!(model, DT)
    work = zero(Q)
    # Refine the cell that the ion crosses, step there, then coarsen again.
    for (count, refinements) in enumerate((REFINED, ()))
        before = adaptive_maxwell_diagnostics(model)
        particles, charge = state(model)[1], nodal_charge(model)
        regrid!(model, hierarchy(PLATES, refinements))
        after = adaptive_maxwell_diagnostics(model)
        work += after.modified_energy - before.modified_energy
        @test after.regrid_count == count && after.mesh_work == work
        @test same(state(model)[1], particles)
        @test nodal_charge(model) == charge
        @test gauss_holds(model)
        count == 1 && check_charged_step(model)
    end
    check_charged_step(model)
end

# A neutral marker feels no field, so every wall amount has a closed form.
# Its mass times weight is one. It covers 8 lengths per step at full speed.
neutral() = [markers(1, 0.0, 2.0, (1.5, 2.5, 1.25), (512.0, 64.0, 0.0))]

@testset "Repeated neutral contacts follow the exact bounce path" begin
    model = model_with(neutral(), PLATES; particle_boundary = :specular, max_wall_contacts = 3)
    step!(model, DT)
    ps, result = only(adaptive_yee_particles(model)), adaptive_maxwell_diagnostics(model)
    @test only.(ps.x) == (2.5, 0.5, 1.25) && only.(ps.v) == (-512, 64, 0)
    @test [e.parameter for e in result.wall_events] == [3 // 16, 9 // 16, 15 // 16]
    @test [e.sides[1] for e in result.wall_events] == [1, -1, 1]
    @test result.wall_impulse == ((-1024, 2048), (0, 0), (0, 0)) && iszero(result.wall_work)

    tight = model_with(neutral(), PLATES; particle_boundary = :specular, max_wall_contacts = 2)
    initial = state(tight)
    @test_throws ArgumentError step!(tight, DT)
    @test same(state(tight), initial)

    # Speeds 512, 384 and 192 give two contacts and an end point of 15/16.
    lossy = ((1 // 2, 3 // 4), (1, 1), (1, 1))
    damped = (particle_boundary = :restitution, normal_restitution = lossy)
    model = model_with(neutral(), PLATES; damped...)
    step!(model, DT)
    ps, result = only(adaptive_yee_particles(model)), adaptive_maxwell_diagnostics(model)
    @test only.(ps.x) == (0.9375, 0.5, 1.25) && only.(ps.v) == (192, 64, 0)
    @test [e.parameter for e in result.wall_events] == [3 // 16, 11 // 16]
    @test result.wall_impulse == ((-576, 896), (0, 0), (0, 0))
    @test result.wall_work == result.last_kinetic_change == (192^2 - 512^2) // 2
    @test iszero(result.particle_work_defect_after_wall)

    # A fully inelastic plate holds the marker in later steps too.
    sticky = ((1, 0), (1, 1), (1, 1))
    model = model_with(neutral(), PLATES; damped..., normal_restitution = sticky)
    for y in (0.5, 1.5)
        step!(model, DT)
        ps = only(adaptive_yee_particles(model))
        @test only.(ps.x) == (3, y, 1.25) && only.(ps.v) == (0, 64, 0)
    end
end

# The refined mesh takes two fine intervals per macro step.
@testset "Multirate steps keep charge, work, restart and regrid ledgers" begin
    options = (particle_boundary = :specular, multirate_dt = DT)
    model = model_with(charged(), PLATES; refinements = REFINED, options...)
    check_charged_step(model)
    result = adaptive_maxwell_diagnostics(model)
    @test result.level_intervals == ((0, 1), (1, 2)) && result.finest_dt == DT / 2
    @test result.step == 1 && result.finest_step == 2 && result.wall_contact_count == 2
    @test sum(i -> i.current_work, result.last_intervals) == result.last_current_work
    @test sum(i -> i.kinetic_change, result.last_intervals) == result.last_kinetic_change
    balance(r) = r.initial_field_energy + r.total_splitting_work + r.total_roundoff_work -
        r.total_current_work
    @test result.field_energy == balance(result)

    restarted = model_with(charged(), PLATES; refinements = REFINED, options...)
    mktempdir() do dir
        path = joinpath(dir, "multirate.chk")
        save_checkpoint(path, model)
        load_checkpoint!(restarted, path)
    end
    foreach(m -> step!(m, DT), (model, restarted))
    @test same(state(restarted), state(model))

    # Coarsening removes the fine level, so one interval spans the macro step.
    before = adaptive_maxwell_diagnostics(model)
    particles, charge = state(model)[1], nodal_charge(model)
    regrid!(model, hierarchy(PLATES))
    after = adaptive_maxwell_diagnostics(model)
    @test after.level_intervals == ((0, 1),) && after.finest_dt == DT
    @test after.mesh_work == after.field_energy - before.field_energy
    @test same(state(model)[1], particles) && nodal_charge(model) == charge
    check_charged_step(model)
    final = adaptive_maxwell_diagnostics(model)
    @test final.step == 3 && final.finest_step == 5 && final.steps_since_regrid == 1
    @test final.field_energy == balance(final) + final.mesh_work
end

@testset "Multirate contacts use the fine clock and its budget" begin
    options = (refinements = REFINED, particle_boundary = :specular, multirate_dt = DT)
    model = model_with(neutral(), PLATES; options..., max_wall_contacts = 2)
    step!(model, DT)
    ps, result = only(adaptive_yee_particles(model)), adaptive_maxwell_diagnostics(model)
    @test only.(ps.x) == (2.5, 0.5, 1.25) && only.(ps.v) == (-512, 64, 0)
    parameters = [[e.parameter for e in interval.events] for interval in result.last_wall_intervals]
    @test parameters == [[3 // 8], [1 // 8, 7 // 8]]
    @test result.wall_impulse == ((-1024, 2048), (0, 0), (0, 0)) && iszero(result.wall_work)

    # Only the second interval exceeds one contact. The macro step rolls back.
    tight = model_with(neutral(), PLATES; options..., max_wall_contacts = 1)
    initial = state(tight)
    @test_throws ArgumentError step!(tight, DT)
    @test same(state(tight), initial)
end

@testset "Thermal plates and corners re-emit the prescribed distribution" begin
    n, mass = 4096, 4.0
    x_face, y_face = (0.25, 1.0, 4.0), (2.0, 0.5, 1.0)
    x_drift, y_drift = (0.0, 0.5, -0.25), (0.125, 0.0, 0.75)
    ones3 = (1, 1, 1)
    # At a corner each normal keeps its own face. The free component takes the
    # mean temperature and mean drift of both faces.
    plate = (; periodic = PLATES, start = (2.875, 1.25, 1.5), incoming = (64.0, 0.5, 0.0))
    corner = (; periodic = EDGES, start = (2.875, 2.875, 1.5), incoming = (64.0, 64.0, 0.5))
    cases = (
        (; plate..., normals = 1:1, temperature = x_face, drift = x_drift),
        (; corner..., normals = 1:2, temperature = (0.25, 0.5, 2.5), drift = (0.0, 0.0, 0.25)),
    )
    for case in cases
        faces = length(case.normals)
        model = model_with(
            [markers(n, 0.0, mass, case.start, case.incoming)],
            case.periodic;
            particle_boundary = :thermal,
            wall_seed = 17,
            max_wall_contacts = faces * n,
            wall_temperature = ((ones3, x_face), faces == 2 ? (ones3, y_face) : NONE, NONE),
            wall_velocity = ((NONE[1], x_drift), faces == 2 ? (NONE[1], y_drift) : NONE, NONE),
        )
        step!(model, DT)
        ps, result = only(adaptive_yee_particles(model)), adaptive_maxwell_diagnostics(model)
        @test length(result.wall_events) == n && result.wall_contact_count == faces * n
        @test all(e -> e.parameter == 1 // 8, result.wall_events)
        for d = 1:3
            variance = case.temperature[d] / mass
            if d in case.normals
                speed = sqrt(pi * variance / 2)
                @test all(<(0), ps.v[d])
                @test near(ps.v[d], -speed, sqrt(2 * variance - speed^2))
                @test near(abs2.(ps.v[d]), 2 * variance, 2 * variance)
            else
                centered = ps.v[d] .- case.drift[d]
                @test near(centered, 0, sqrt(variance))
                @test near(abs2.(centered), variance, sqrt(2) * variance)
            end
        end
        # Momentum and energy lost by the markers reach the plates.
        marker_mass = Q(mass) / 2
        lost = ntuple(d -> marker_mass * (n * Q(case.incoming[d]) - sum(Q, ps.v[d])), 3)
        impulses = [result.wall_vector_impulse[d][side] for d = 1:3 for side = 1:2]
        @test reduce((a, b) -> map(+, a, b), impulses) == lost
        @test result.wall_work == result.last_kinetic_change
        @test result.wall_work == -(result.wall_heat + result.wall_mechanical_energy)
        driven = sum(zip((x_drift, y_drift), case.normals)) do (drift, d)
            sum(map((u, p) -> Q(u) * p, drift, result.wall_vector_impulse[d][2]))
        end
        @test result.wall_mechanical_energy == driven
    end
end
end
