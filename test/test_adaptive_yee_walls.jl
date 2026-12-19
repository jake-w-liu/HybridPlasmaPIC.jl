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
const OPEN = (nothing, nothing)

model_with(species, periodic; refinements = (), options...) =
    AdaptiveYeeEMPIC(AdaptiveYeeCoupling(hierarchy(periodic, refinements)), species; options...)

# First moment of the charge that Ohmic current has moved.
function material_moment(model)
    charge = get(adaptive_maxwell_diagnostics(model), :material_charge, nothing)
    charge === nothing && return (zero(Q), zero(Q), zero(Q))
    vertices = model.coupling.topology.vertices
    return ntuple(d -> sum(charge .* getindex.(vertices, d)), 3)
end

# One closed step. Reflection moves no charge through a plate, so charge and
# particle current follow from the end positions alone. Ohmic current carries
# the change in the material's own first moment.
function check_charged_step(model, dt = DT)
    before = adaptive_yee_particles(model)
    displaced, scale = displacement(model)
    opening = material_moment(model)
    step!(model, dt)
    after = adaptive_yee_particles(model)
    total, first_moment, shift = zero(Q), (zero(Q), zero(Q), zero(Q)), zero(Q)
    for (a, b) in zip(before, after), p in eachindex(b.weight)
        x = position(b, p)
        total += Q(b.q) * Q(b.weight[p])
        first_moment = map(+, first_moment, moment(b.q, b.weight[p], x))
        shift += Q(b.q) * Q(b.weight[p]) * (x[1] - position(a, p)[1])
    end
    closing = material_moment(model)
    @test nodal_charge(model) == (total, map(+, first_moment, closing))
    shift += closing[1] - opening[1]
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
    mixed = (((law = :thermal, temperature = (1, 2, 1)), :specular), OPEN, OPEN)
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
    balance(r) =
        r.initial_field_energy + r.total_splitting_work + r.total_roundoff_work -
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

@testset "Interfaces, diagonal media and conductors keep charge and current" begin
    mesh = hierarchy(PLATES, REFINED)
    layered(inner, outer) = [lower[1] < 1 ? inner : outer for lower in mesh.lower]
    media = (
        (permittivity = layered(2, 3 // 2), permeability = layered(1, 2)),
        (permittivity = (2, 3 // 2, 1), permeability = (1, 3 // 2, 2)),
        (permittivity = 3 // 2, conductivity = layered(0, 8)),
    )
    for medium in media
        model = model_with(
            charged(),
            PLATES;
            refinements = REFINED,
            particle_boundary = :specular,
            medium...,
        )
        # Diagonal media have a smaller stability bound. A multiple of three
        # keeps the contacts at 1/128 away from the ends of shorter steps.
        dt = min(DT, 3 * exp2(floor(log2(maxwell_cfl(model))) - 2))
        foreach(_ -> check_charged_step(model, dt), 1:max(2, ceil(Int, DT / dt)))
        @test adaptive_maxwell_diagnostics(model).time > 1 / 128
        haskey(medium, :conductivity) || continue
        result = adaptive_maxwell_diagnostics(model)
        @test result.last_joule_work > 0 && !iszero(material_moment(model)[1])
        @test iszero(sum(result.material_charge))
    end
end

# A uniform field between the plates has no curl. With a = sigma*dt/(2*epsilon)
# = 1/3 its midpoint is 3/4 and its end value 1/2 of the opening value.
@testset "A uniform conductor relaxes a uniform field by the midpoint rule" begin
    coupling = AdaptiveYeeCoupling(hierarchy(PLATES, REFINED))
    edges = coupling.topology.edges
    along(edge) = edge.axis == 1 ? Float64(edge.upper[1] - edge.lower[1]) : 0.0
    resting = [markers(1, 0.0, 1.0, (1.5, 1.5, 1.5), (0.0, 0.0, 0.0))]
    model = AdaptiveYeeEMPIC(
        coupling,
        resting;
        particle_boundary = :specular,
        permittivity = 3 // 2,
        conductivity = 64,
        electric = 4 .* along.(edges),
    )
    step!(model, DT)
    result = adaptive_maxwell_diagnostics(model)
    volume = 27
    @test result.electric == 2 .* along.(edges) && all(iszero, result.magnetic)
    @test result.last_joule_work == 3^2 * volume
    @test result.electric_energy == (3 // 2) * 2^2 * volume / 2
    # The current ends on the plates, so no charge stays between them. The model
    # keeps no current along a plate, so the refined corner may leave a y or z
    # moment inside the plates.
    @test material_moment(model)[1] == 3 * volume && iszero(sum(result.material_charge))
    between = [0 < vertex[1] < 3 for vertex in coupling.topology.vertices]
    @test any(between) && all(iszero, result.material_charge[between])
end

# The charge is 2^-40, so its own field does not change a nonzero stored velocity,
# while the wall potential sets a normal barrier of 2048. The fast markers have
# normal energy 8192 and the slow ones 512.
@testset "Sheath plates reflect slow markers and re-emit fast ones" begin
    n, mass, charge = 1024, 4.0, 2.0^-40
    temperature = (256, 1, 4)
    populations() = [
        markers(n, charge, mass, (2.875, 1.25, 1.5), (64.0, 0.5, 0.25)),
        markers(n, charge, mass, (2.875, 1.25, 1.5), (16.0, 0.5, 0.25); first_id = n + 1),
    ]
    for barrier in (2048, -2048)
        sheath = (law = :sheath, temperature, wall_potential = barrier * 2.0^40)
        options = (
            particle_boundary = :mixed,
            wall_laws = ((:specular, sheath), OPEN, OPEN),
            wall_seed = 17,
        )
        model = model_with(populations(), PLATES; options...)
        check_charged_step(model)
        species, result = adaptive_yee_particles(model), adaptive_maxwell_diagnostics(model)
        @test result.wall_contact_count == 2n
        emitted = barrier > 0 ? species[1:1] : species
        for ps in emitted
            # Both signs leave an exponential excess above the larger of zero
            # and the barrier, with the wall temperature as its mean.
            excess = mass / 2 .* abs2.(ps.v[1]) .- max(barrier, 0)
            @test all(<(0), ps.v[1]) && all(>(0), excess)
            @test near(excess, temperature[1], temperature[1])
            for d = 2:3
                variance = temperature[d] / mass
                @test near(ps.v[d], 0, sqrt(variance))
                @test near(abs2.(ps.v[d]), variance, sqrt(2) * variance)
            end
        end
        if barrier > 0
            slow = species[2]
            @test all(==(-16), slow.v[1]) && all(==(0.5), slow.v[2]) && all(==(0.25), slow.v[3])
        end
        # Each marker has mass times weight 2 and opposing plate impulse.
        lost = 2 * (n * (64 + 16) - sum(ps -> sum(Q, ps.v[1]), species))
        @test result.wall_vector_impulse[1][2][1] ≈ lost
        # The markers' own field does the remaining work.
        heat = result.wall_heat_by_face[1][2]
        @test abs(heat + result.last_kinetic_change) <= eps() * heat

        restarted = model_with(populations(), PLATES; options...)
        mktempdir() do dir
            path = joinpath(dir, "sheath.chk")
            save_checkpoint(path, model)
            load_checkpoint!(restarted, path)
        end
        @test same(state(restarted), state(model))
    end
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
