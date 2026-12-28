# Implicit midpoint particles and fields between two conducting plates, in cells of equal and of
# unequal widths.
using HybridPlasmaPIC, LinearAlgebra, Test, Main.TestSupport
include("support/implicit_yee.jl")

const EQUAL = YeeGrid((4,), (4.0,); boundaries = (:pec,))
const UNEQUAL = NonuniformYeeGrid([0, 0.5, 1.5, 2.25, 4])
const UNIFORM, NODAL = 1 / 8, [1, -1 / 2, 0, 1 / 4, 2]

# Three electrons and two ions. The plates balance the net charge of the plasma.
function cavity(
    grid;
    fast = 1.0,
    x = ([0.3, 1.45, 3.7], [0.9, 2.4]),
    v = ([-2.0 0.5 fast; 0.2 0.4 0.6; 0.3 0.2 0.1], [-0.3 0.3; 0.0 0.2; 0.3 0.2]),
    weights = ([9, 10, 11] / 32, [9, 10] / 32),
    masses = (1, 2),
    normal = 0.1,
    density = 0.0,
    options...,
)
    species = map([1, 2]) do s
        ps = ParticleSet{1,Float64}(length(x[s]); q = (-1, 1)[s], m = masses[s])
        ps.x[1] .= x[s]
        ps.weight .= weights[s]
        foreach(c -> ps.v[c] .= v[s][c, :], 1:3)
        return ps
    end
    st = ImplicitYeeEMPICStepper(
        grid,
        species;
        shape = YeeTriangularCloud(5 / 8),
        c = C,
        background_charge = density,
        nonlinear_rtol = 1e-3,
        max_newton = 60,
        options...,
    )
    st.fields.E[1] .= normal
    st.fields.E[2][2:4] .= [0.2, -0.1, 0.15]
    st.fields.E[3][2:4] .= [-0.05, 0.1, 0.2]
    st.fields.B[2] .= [0.02, -0.04, 0.03, 0.01]
    st.fields.B[3] .= [0.05, 0.01, -0.03, 0.04]
    return init!(st, species), species
end

# Six models cover the options. In three of them no particle may reach a plate: single orbits in
# equal cells, and in unequal cells orbits of several legs and relativistic orbits, which two tasks
# share.
single(; options...) = cavity(EQUAL; particle_boundary = :reject, options...)
legs(; options...) = cavity(UNEQUAL; subcycles = (4, 2), options...)
shared(; options...) =
    cavity(UNEQUAL; kinematics = :relativistic, orbit_tiles = 2, density = NODAL, options...)
# In the other three the orbits turn back at the plates: single orbits and orbits of several legs
# in equal cells, and relativistic orbits in unequal cells.
reflecting = (; particle_boundary = :specular, density = UNIFORM)
bounced(; options...) = cavity(EQUAL; reflecting..., fast = 36.0, options...)
folded(; options...) = bounced(; subcycles = (4, 2), options...)
mirrored(; options...) =
    cavity(UNEQUAL; reflecting..., fast = 64.0, kinematics = :relativistic, options...)
wall(st) = implicit_yee_em_diagnostics(st).specular_wall

@testset "A transverse plate field must match the accepted interval" begin
    for build in (single, legs, mirrored)
        st, species = build()
        step!(st, species, 1 / 16)
        before = st.fields.E[2][2]
        st.fields.E[2][2] = -before
        @test_throws "closing fields differ" implicit_yee_em_diagnostics(st)
        @test_throws "closing fields differ" step!(st, species, 0)
        @test_throws "closing fields differ" step!(st, species, 1 / 32)
        st.fields.E[2][2] = before
        current = copy(st.J[2])
        fill!(st.J[2], 0)
        @test_throws "current differs from the reported grid work" implicit_yee_em_diagnostics(st)
        copyto!(st.J[2], current)
        @test step!(st, species, 1 / 32) === st
    end
end

@testset "Orbits between the plates solve the midpoint equations" begin
    for (build, density) in ((single, 0.0), (legs, 0.0), (shared, NODAL))
        st, species = build(; nonlinear_rtol = 1e-12)
        @test implicit_yee_em_diagnostics(st).surface_charge_change == (0, 0)
        check_step(st, species, 1 / 16; density)
        check_step(st, species, 1 / 32; density)
    end
    # The sums are exact, so they do not depend on the number of tasks.
    alone, together = map((1, 3)) do orbit_tiles
        st, species = shared(; orbit_tiles)
        step!(st, species, 1 / 16)
        return contents(st.fields, st.J, st.charge_np1, st.last_report, species)
    end
    @test isempty(differences(alone, together))
end

@testset "Orbits that turn back at the plates solve the midpoint equations" begin
    density = UNIFORM
    # The fastest electron touches the plates three times.
    st, species = folded(; max_wall_contacts = 3)
    check_step(st, species, 1 / 4; density)
    @test wall(st).counts == (2, 2)
    check_step(st, species, 1 / 8; density)
    @test wall(st).counts == (1, 0)
    st, species = bounced()
    @test wall(st) === nothing
    check_step(st, species, 1 / 4; density)
    @test wall(st).counts == (2, 2)
    st, species = mirrored(; max_wall_contacts = 2)
    check_step(st, species, 2; density)
    @test wall(st).counts == (2, 1)
end

@testset "Trial points between the plates agree with exact numbers" begin
    foreach(build -> check_trial(build()..., 1 / 16), (single, legs, shared))
    foreach(build -> check_trial(build()..., 1 / 4), (bounced, folded))
    check_trial(mirrored()..., 2.0)
    # Only exact numbers may find that an orbit leaves the cavity.
    st, species = single()
    H._pyee_stage!(st, species, 1 / 16)
    z = fill(100.0, length(st.work.z))
    @test H._pyee_trial_residual!(zero(z), st, z) === nothing
    check_inputs("pec_wall_crossing" => () -> H._pyee_residual!(zero(z), st, z))
end

# The field pulls a light electron back to the left plate. All others have no charge.
returning = (;
    x = ([1 / 16, 2, 2.5], [1, 3]),
    v = ([-1 0 0; 0.2 0 0; 0.3 0 0], zeros(3, 2)),
    weights = ([2.0^-10, 0, 0], [0, 0]),
    masses = (1 / 64, 2),
    normal = 0.75,
)

@testset "A later leg may return to the same plate" begin
    st, species = folded(; returning..., max_wall_contacts = 2)
    check_step(st, species, 1 / 4; density = UNIFORM)
    contacts = [(event.side, ceil(4 * event.fraction)) for event in wall(st).contacts]
    @test contacts == [(1, 1), (1, 4)]
end

@testset "Contacts at the ends of a leg count once" begin
    # Heavy particles keep their speeds. The first electron starts on a plate and flies outward.
    # The second one arrives at the end of the step, and an ion at the end of its first leg.
    st, species = folded(;
        x = ([0, 2, 1], [3, 1]),
        v = ([-2 4 0; 0 0 0; 0 0 0], [4 0; 0 0; 0 0]),
        masses = (2.0^60, 2.0^60),
    )
    check_step(st, species, 1 / 2; density = UNIFORM)
    contacts = [(event.side, event.fraction) for event in wall(st).contacts]
    @test contacts == [(1, 0), (2, 1), (2, 1 // 2)]
    @test (species[1].x[1], species[2].x[1]) == ([1, 4, 1], [3, 1])
    check_step(st, species, 1 / 2; density = UNIFORM)
    @test wall(st).counts == (0, 0)

    # A leg from a plate turns back at once exactly if its first velocity points outward, and a
    # leg to a plate must leave it with a velocity that points inward.
    leg(x, travel, opening, closing) =
        () -> H._pyee_check_specular_leg(
            H._pyee_specular_path(Q(x), Q(travel), Q(4), 1),
            Q(x),
            opening,
            closing,
            Q(4),
        )
    @test leg(0, 1, 0, 1)() === leg(4, 1, 1, -1)() === leg(3, 1, 1, -1)() === nothing
    check_inputs(
        "pec_opening_contact" => leg(0, 1, -1, 1),
        "pec_opening_contact" => leg(4, -1, 1, -1),
        "pec_incident_momentum" => leg(0, -1, 0, -1),
        "pec_terminal_release" => leg(3, 1, 1, 0),
        "pec_terminal_release" => leg(1, -1, -1, 0),
    )
end

@testset "A failed solve leaves the model unchanged" begin
    # The field stops this electron before it reaches the right plate. The equations have a
    # second solution with a contact at which it already flies away from the plate.
    stopped = (;
        returning...,
        x = ([3.9, 2, 2.5], [1, 3]),
        v = ([1 0 0; 0 0 0; 0 0 0], zeros(3, 2)),
        normal = 0.5,
    )
    failures = [
        ["initial_domain", "pec_wall_crossing"] => (1 / 4, single()),
        ["initial_domain", "pec_wall_crossing"] => (1 / 4, legs()),
        ["initial_domain", "pec_wall_contact_budget"] =>
            (1 / 4, folded(; max_wall_contacts = 2)),
        ["initial_domain", "pec_wall_contact_budget"] => (2, mirrored(; max_wall_contacts = 1)),
        ["backtrack_limit", "pec_wall_contact_budget"] =>
            (1 / 4, folded(; returning..., max_wall_contacts = 1)),
        ["endpoint_domain", "pec_incident_momentum"] => (1 / 4, mirrored(; stopped...)),
    ]
    for (message, (dt, (st, species))) in failures
        check_rejected(() -> step!(st, species, dt), message, st, species)
        @test !st.busy[]
    end
end

advance!(st, species) = step!(st, species, 1 / 16)

@testset "An invisible change to a starting position cannot suppress a plate contact" begin
    ps = ParticleSet{1,Float64}(1; q = 0, m = 1)
    ps.x[1][1] = ps.weight[1] = 1
    ps.v[1][1] = -1
    species = [ps]
    st = ImplicitYeeEMPICStepper(
        EQUAL,
        species;
        shape = YeeTriangularCloud(0.5),
        particle_boundary = :specular,
        subcycles = 2,
    )
    init!(st, species)
    for i = 0:2
        saved = H._checkpoint_state(st, species)
        orbit = saved.orbit_phase.orbit
        # Shift both endpoints together. Replay alone cannot detect the
        # change. After a step the coordinate can be finer than Float64
        # but its reduced denominator must still be a power of two.
        shift = 1 // ((i == 2 ? 3 : 1) * big(2)^55)
        orbit.positions[1] += shift
        i > 0 && (orbit.interval.opening[1] += shift)
        @test Float64(orbit.positions[1]) == only(ps.x[1])
        restore!() = H._restore_checkpoint_state!(st, species, saved)
        check_rejected(restore!, "subcycle", st, species)
        i < 2 && step!(st, species, 1 / 8)
    end
    step!(st, species, 3 / 4)
    @test (only(ps.x[1]), only(ps.v[1]), wall(st).counts) == (0, 1, (1, 0))
end

@testset "Restarts continue straight orbits, and damaged files are refused" begin
    phase(; changes...) = s -> merge(s, (; orbit_phase = replaced(s.orbit_phase; changes...)))
    damage(change!) = s -> (change!(s); s)
    layout = "particles or nonlinear solution differ in layout"
    old = :newton_forward_jv_gmres_identity_armijo_v1
    refused = [
        "family/schema/phase" => edit(; integrator = :implicit_periodic_yee_cloud_midpoint),
        "family/schema/phase" => edit(; schema = 2),
        "solver policies must match" =>
            s -> (; s..., configuration = (; s.configuration..., solver = old)),
        "has an interval witness" => edit(; unstepped...),
        "requires its straight interval witness" => edit(; orbit_phase = nothing),
        "opening clock differs" => phase(; opening_time = 1.0),
        "opening clock differs" =>
            s -> merge(
                phase(; opening_time = floatmin(Float64))(s),
                (; step = 2, last_report = replaced(s.last_report; step = 2)),
            ),
        layout => damage(s -> pop!(s.orbit_phase.opening)),
        layout => damage(s -> s.orbit_phase.opening[1] = 5),
        layout => damage(s -> pop!(s.orbit_phase.velocity[2])),
        layout => damage(s -> pop!(s.orbit_phase.solution)),
        layout => damage(s -> s.orbit_phase.solution[1] = NaN),
        "zero tangential E and normal B" => damage(s -> s.orbit_phase.fields.E[2][1] = 1),
        "zero tangential E and normal B" => damage(s -> s.fields.B[1] .= 1),
        "zero tangential electric data" => damage(s -> s.current[3][5] = 1),
        "changed total deposited charge" => damage(s -> s.charge_n[1] += 1),
        "opening charge or charge scale" => damage(s -> s.orbit_phase.opening[1] += 1 / 8),
        "paths, fields or work differ" => damage(s -> s.fields.E[2][2] += 1),
    ]
    check_restart(single, advance!; refused)
end

@testset "Restarts continue orbits with contacts, and damaged files are refused" begin
    ledger(change) =
        s -> merge(s, (; orbit_phase = replaced(s.orbit_phase; wall = change(s.orbit_phase.wall))))
    first_contact(; changes...) =
        ledger(w -> (w.contacts[1] = merge(w.contacts[1], (; changes...)); w))
    function turned(s)
        (; incoming, impulse) = s.orbit_phase.wall.contacts[1]
        return first_contact(; incoming = map(-, incoming), impulse = -impulse)(s)
    end
    # The sum of both impulses belongs to the momentum of the particles, their parts do not.
    split = ledger() do w
        lorentz_impulse, residual_impulse = w.lorentz_impulse .+ 1, w.residual_impulse .- 1
        return merge(w, (; lorentz_impulse, residual_impulse))
    end
    refused = Pair[
        "differs from its wall policy"=>s->merge(s, (; orbit_phase = s.orbit_phase.orbit)),
        "contacts differ from their clock"=>ledger(w -> nothing),
        "unassigned rows"=>ledger(w -> (resize!(w.contacts, 5); w)),
        "population is outside its phase"=>first_contact(; population = 3),
        "lacks outward incidence"=>turned,
        "differs from its contact list"=>ledger(w -> merge(w, (; counts = (3, 1)))),
        "differs from its contact list"=>ledger(w -> merge(w, (; wall_impulse = (Q(1), Q(1))))),
        "wall momentum differs from its solve report"=>ledger(
            w -> merge(w, (; lorentz_impulse = w.lorentz_impulse .+ 1)),
        ),
        "contacts or momentum differ on replay"=>split,
    ]
    wrong = ((; slot = 4), (; id = UInt64(9)), (; tag = UInt32(9)), (; side = 3), (; ordinal = 2))
    for changes in (wrong..., (; fraction = Q(2)), (; impulse = Q(1)))
        push!(refused, "contact or identity is inconsistent" => first_contact(; changes...))
    end
    check_restart(folded, (st, s) -> step!(st, s, 1 / 4); refused)

    refused = [
        "contact interval witness" => s -> merge(s, (; orbit_phase = s.orbit_phase.opening)),
        "contacts or momentum differ on replay" => split,
    ]
    check_restart(mirrored, (st, s) -> step!(st, s, 2); refused)
end

@testset "Each combination of options has its own file format" begin
    # Reflections add 4 and a background 2 to the number 1 or 2, and substeps add 128.
    schemas = map(build -> H._pyee_checkpoint_schema(first(build())), (single, legs, shared))
    @test schemas == (1, 1 + 128, 2 + 2)
    schemas = map(build -> H._pyee_checkpoint_schema(first(build())), (bounced, folded, mirrored))
    @test schemas == (1 + 4 + 2, 1 + 4 + 2 + 128, 2 + 4 + 2)
end

@testset "Invalid arguments are refused" begin
    on(build; options...) = () -> build(; options...)
    rounded = YeeGrid((3,), (2.75,); boundaries = (:pec,))
    check_inputs(
        "one cloud and exactly tiled plates" => () -> cavity(rounded; particle_boundary = :reject),
        "one cloud and exactly tiled plates" => on(single; shape = (YeeTriangularCloud(0.5),)),
        "requires one triangular cloud" => on(shared; shape = (YeeTriangularCloud(0.5),)),
        "particle_boundary=:reject or :specular" => on(single; particle_boundary = :periodic),
        "contact budget must be an integer" => on(folded; max_wall_contacts = true),
        "compatible PEC wall contact budget" => on(folded; max_wall_contacts = 0),
        "requires the identity preconditioner" => on(single; preconditioner = :vacuum_maxwell),
        "orbit_tiles must be a positive integer" => on(shared; orbit_tiles = 0),
        "orbit_tiles must be a positive integer" => on(shared; orbit_tiles = true),
        "orbit_tiles requires event-free orbits" => on(shared; subcycles = 2),
        "orbit_tiles requires event-free orbits" => on(mirrored; orbit_tiles = 2),
        "background density must be finite" => on(shared; density = Inf),
        "must match the finite nodal array" => on(shared; density = zeros(4)),
        "must match the finite nodal array" => on(shared; density = fill(NaN, 5)),
    )
    for (message, damage!) in (
        "geometry layout differs" => grid -> pop!(grid._dual),
        "exact node differs" => grid -> grid._nodes[2] += 1 / 8,
        "cell width differs" => grid -> grid._width[1] += 1 // 8,
        "dual width differs" => grid -> grid._dual[1] += 1 // 8,
    )
        grid = deepcopy(UNEQUAL)
        damage!(grid)
        check_inputs(message => () -> cavity(grid))
    end
end

@testset "Damaged models are refused" begin
    function after(change!; build = single)
        return function ()
            run = build()
            change!(run...)
            return advance!(run...)
        end
    end
    check_inputs(
        "finite coordinate chart" => after((_, s) -> s[1].x[1][1] = nextfloat(4.0)),
        "zero tangential E and normal B" => after((st, _) -> st.fields.E[3][5] = 1),
        "zero tangential electric data" => after((st, _) -> st.J[2][1] = 1),
        "nonuniform PEC requires zero tangential electric data" =>
            after((st, _) -> st.fields.E[3][5] = 1; build = shared),
        "wall history requires its specular policy" =>
            after((st, _) -> st.orbit_phase = first(folded()).orbit_phase; build = legs),
        "reflection storage differs" =>
            after((st, _) -> empty!(st.work.specular.paths); build = mirrored),
        "fixed configuration changed" =>
            after((st, _) -> pop!(st.work.nonuniform.tiles); build = shared),
        "orbit tile has the wrong grid layout" =>
            after((st, _) -> pop!(st.work.nonuniform.tiles[1].charge); build = shared),
    )
end

@testset "A subcycle remainder must lie on the displacement lattice" begin
    for T in (Float32, Float64), legs in (2, 4)
        grid = YeeGrid((4,), (T(4),); boundaries = (:pec,))
        p = ParticleSet{1,T}(1; q = 0, m = 1)
        p.x[1][1] = p.weight[1] = one(T)
        p.v[1][1] = -one(T)
        species = [p]
        st = ImplicitYeeEMPICStepper(
            grid,
            species;
            shape = YeeTriangularCloud(T(1 / 2)),
            particle_boundary = :specular,
            subcycles = legs,
        )
        init!(st, species)
        for _ = 1:2
            step!(st, species, T(1 / 8))
        end
        original = saved_state(st, species)
        # Both shifted states round to the same public coordinates. Either
        # would miss the next terminal reflection. The first shift is
        # finer than any two factors in T. The second cannot arise from
        # the known steps of 1/8 even though it is a product of two floats.
        quantum = Q(nextfloat(zero(T)))
        for shift in (quantum^2 / 2, quantum^2)
            s = deepcopy(H._checkpoint_state(st, species))
            orbit = s.orbit_phase.orbit
            orbit.positions[1] += shift
            orbit.interval.opening[1] += shift
            @test T(only(orbit.positions)) == only(p.x[1])
            @test_throws "exact subcycle coordinate" H._restore_checkpoint_state!(st, species, s)
            @test isempty(differences(saved_state(st, species), original))
        end
        step!(st, species, T(3 / 4))
        @test only(p.x[1]) == 0 && only(p.v[1]) == 1
        @test implicit_yee_em_diagnostics(st).specular_wall.counts == (1, 0)
        # For a longer record the earlier steps are no longer known.
        # The universal lower limit on spacing still applies.
        phase = st.orbit_phase.orbit
        phase.interval.opening[1] += quantum^2 / 2
        @test_throws "opening position differs" step!(st, species, zero(T))
        phase.interval.opening[1] -= quantum^2 / 2
        @test step!(st, species, zero(T)) === st
    end
end
