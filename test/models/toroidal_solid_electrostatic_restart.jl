# Restarts of the electrostatic solid torus with every law of the wall.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/saved_states.jl")
include("support/toroidal_solid.jl")

const HOT = (wall_temperature = 1 / 64, wall_seed = 3)
const MASK = (false, true, true, false, false)
const COLLECTING = (particle_boundary = :absorbing, absorbing_facets = MASK)
# The order gives the format number. An imported mesh adds seven.
const LAWS = (
    reject = (;),
    specular = (; particle_boundary = :specular),
    normal = (particle_boundary = :specular, normal_restitution = 0.75),
    tangential = (particle_boundary = :specular, poloidal_restitution = 0.5),
    thermal = (; particle_boundary = :thermal, HOT...),
    collecting = COLLECTING,
    mixed = (; COLLECTING..., HOT...),
)

# Two populations whose own field stays far below the rounding of the velocities.
function torus(law, mesh = BOX)
    places = [(0.25, -0.125), (-0.5, 0.25), (0.125, 0.5), (-0.375, -0.5)]
    velocity = [(1.25, 0.5, 0.75), (-1.0, 0.75, -0.5), (0.5, -1.0, 1.5), (-0.75, 0.25, 1.0)]
    ions = markers(places, velocity; weight = 2.0^-60)
    electrons = markers(places[1:2], velocity[3:4]; q = -1, m = 1 / 4, weight = 2.0^-60)
    electrons.id .= 11:12
    return init!(ToroidalSolidElectrostaticPIC(mesh, [ions, electrons]; LAWS[law]...))
end
none(rows) = rows[1:0]

@testset "Each law of the wall has its own format" begin
    schema(mesh) = [H._checkpoint_state(torus(law, mesh)).schema for law in keys(LAWS)]
    @test schema(disk((1, 5))) == 1:7
    @test schema(BOX) == 8:14
end

@testset "Float32 mixed walls retain the original thermal slot after compaction" begin
    mesh = ToroidalSolidGrid(
        [(3, 0), (2, -1), (4, -1), (4, 1), (2, 1)],
        [(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 2)];
        R0 = 3,
        T = Float32,
    )
    function fresh()
        p = ParticleSet{3,Float32}(2; q = 0)
        p.x[1] .= 0
        p.x[2] .= (-0.5, 0.5)
        p.x[3] .= 0
        p.v[3] .= (-1, 1)
        p.tag .= (17, 29)
        return init!(
            ToroidalSolidElectrostaticPIC(
                mesh,
                [p];
                particle_boundary = :absorbing,
                absorbing_facets = (true, true, false, true),
                HOT...,
            ),
        )
    end
    advance!(st) = step!(st, 0.5f0)
    st = advance!(fresh())
    @test only(st.owners).id == [2]
    @test only(st.owners).tag == [29]
    @test only(toroidal_solid_diagnostics(st).thermal_wall.contacts).address.slot == 2
    check_restart(fresh, advance!)
end

@testset "A solid electrostatic opening must admit every preceding advance" begin
    p = markers([(0.0, 0.0)], [(0, 0, 0)]; q = 0)
    st = init!(ToroidalSolidElectrostaticPIC(BOX, [p]))
    step!(step!(st, nextfloat(0.0)), 1 / 32)
    saved = H._checkpoint_state(st)
    @test saved.time == saved.last_dt && saved.opening_time == nextfloat(0.0)
    @test H._restore_checkpoint_state!(st, saved) === st
    # The clock has exactly one positive tick available before the last step.
    check_damage(st, "lacks its opening phase" => put(3, :step))
end

@testset "A restart repeats free flights" begin
    fresh() = torus(:reject, disk((2, 8)))
    check_restart(fresh, st -> step!(st, 1 / 16))
    check_damage(
        step!(fresh(), 1 / 16),
        "family or fixed configuration" => put(raise, :schema),
        "clock or energy ledger differs" => put(-, :initial_energy),
        "lacks its opening phase" => put(raise, :opening_time),
        "population layout differs" => put(none, :ell),
        "marker provenance differs" => put(none, :provenance, 1, :id),
        "canonical phase differs" => put(nothing, :motion),
        "field storage differs" => put(none, :motion, :potential),
        "particle layout, range or turn differs" => put(raise, :motion, :motion, 1, :x, 3, 1),
        "differs from barycentric deposition" => put(raise, :motion, :charge, 1),
        "Poisson receipt differs" => put(raise, :motion, :field, :energy),
        "flight or work differs from replay" => put(nextfloat, :motion, :motion, 1, :radial, 1),
        "first-step work differs" => put(raise, :initial_energy),
    )
    check_damage(fresh(), "has completed-step state" => put(raise, :last_dt))
end

@testset "A restart repeats the contacts with a $law wall" for (law, rows...) in (
    (
        :specular,
        "wall ledger has invalid totals" => put(-1, :wall_contacts),
        "differs from the latest step" => put(0, :wall_contacts),
    ),
    (
        :normal,
        "must match the facets" => put(none, :restitution),
        "does not close its contact and energy" => put(raise, :restitution, 1, :contacts),
    ),
    (
        :tangential,
        "must match the facets" => put(none, :restitution),
        "contact and energy ledgers do not close" => put(raise, :restitution, 1, :contacts),
        "does not close axial momentum" => put(raise, :angular_history, :initial_angular_momentum),
    ),
    (
        :thermal,
        "must match the facets" => put(none, :restitution),
        "contact and energy ledgers do not close" => put(raise, :restitution, 1, :contacts),
        "invalid contact address or value" => put(-, :report, :contacts, 1, :sample, 1),
        "differs from its completed timestep" => put(raise, :report, :duration),
    ),
    (
        :collecting,
        "collected wall shape differs" => put(none, :absorption, :facets),
        "nodal wall charge differs" => put(raise, :absorption, :surface_charge, 1),
        "torque does not close" => put(raise, :absorption, :initial_angular_momentum),
        "seed provenance differs" => put(none, :absorption, :seed_provenance),
    ),
    (
        :mixed,
        "must match its facets" => put(none, :restitution),
        "collector facet carries thermal" => put(raise, :restitution, 2, :contacts),
        "thermal and collector exchanges do not close" => put(none, :report, :thermal_contacts),
    ),
)
    advance!(st) = step!(st, 2.0)
    check_restart(() -> torus(law), advance!)
    check_damage(advance!(torus(law)), rows...)
    @test toroidal_solid_diagnostics(advance!(torus(law))).wall_contacts >= 4
end

@testset "Only a published clock can start the next solid toroidal step" begin
    st = step!(torus(:reject, disk((2, 8))), 1 / 32)
    st.time = 1 / 16
    @test_throws "clock changed" toroidal_solid_diagnostics(st)
    @test_throws "clock changed" step!(st, 1 / 64)
    @test st.step == 1
    st.time = 1 / 32
    step!(st, 1 / 64)
    @test H._checkpoint_state(st).time == 3 / 64
end

@testset "The initial electric and kinetic energies must both be nonnegative" begin
    p = markers([(0.0, 0.0)], [(0, 0, 0)]; q = 0)
    st = init!(ToroidalSolidElectrostaticPIC(BOX, [p]))
    step!(step!(st, 1 / 32), 1 / 32)
    saved = H._checkpoint_state(st)
    for shift in (-1, 1)
        # The sum and the last flight still agree.
        work = map(+, saved.work, (0, 0, -shift, shift))
        check_damage(st, "negative initial energy" => put(work, :work))
        st.cumulative_work = work
        @test_throws "negative initial energy" toroidal_solid_diagnostics(st)
        @test_throws "negative initial energy" step!(st, 1 / 32)
        st.cumulative_work = deepcopy(saved.work)
    end
    @test st.step == 2
    @test H._restore_checkpoint_state!(st, saved) === st
end
