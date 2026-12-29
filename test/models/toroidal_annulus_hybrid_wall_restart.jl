# Runs between the walls of the toroidal annulus that are saved, restored or refused.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing. Loops avoid compiled code for
# each type of record.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/annulus_walls.jl")

const STEP = 1 / 32
# The four contacts of the first step use the whole budget.
mixed(; max_wall_contacts = 4) = plasma(
    STEP;
    runner = true,
    pe0 = 0.25,
    pressure_reservoir = (0.25, 0.5),
    max_wall_contacts,
    MIXED...,
)

@testset "A run between mixed walls restarts bit for bit" begin
    check_restart(mixed, (st, ions) -> step!(st, ions, STEP))
    st, ions = mixed(; max_wall_contacts = 3)
    check_rejected("contact budget exhausted", st, ions) do
        step!(st, ions, STEP)
    end
end

function drift(st, workers)
    stage = st.work.endpoint
    H._tah_copy!(stage, st.owners, st.beta, st.fields.pe)
    receipt = H._tah_material_drift!(st, stage, STEP, 1, workers)
    return receipt, [(map(copy, p.x), map(copy, p.v)) for p in stage.species]
end

@testset "Every split gives the same contacts, draws, receipts and stored particles" begin
    st, ions = plasma(STEP; field = 0.0, runner = true, max_wall_contacts = 4, MIXED...)
    serial = drift(st, 1)
    events = serial[1][2]
    @test [(e.population, e.marker) for e in events] == [(1, 3), (1, 3), (2, 1), (2, 18)]
    # With five ranges the third marker needs a second contact beyond its share.
    # The last marker in the other population has no reserved contact at all.
    for workers in (2, 5, 19)
        @test isequal(drift(st, workers), serial)
    end
    step!(st, ions, STEP)
    @test isequal(st.material.history, serial[1][1])
    @test isequal(st.last_report.events, events)
end

@testset "A grazing failure comes after the earlier markers' contact budget" begin
    for (limit, message) in (
        (2, "annular wall contact budget exhausted"),
        (3, "annular thermal contact requires a strictly outward incident velocity"),
    )
        st, ions = plasma(STEP; field = 0.0, max_wall_contacts = limit, MIXED...)
        p = ions[2]
        # Markers 1 and 2 both reach the inner face. Marker 18 starts at the
        # highest point of the outer face and departs along its tangent.
        p.v[3][2] *= 2
        p.x[1][18] = 0.5
        p.v[1][18] = 1.0
        p.v[3][18] = 0.0
        init!(st, ions)
        for workers in (1, 2, 5)
            @test_throws ArgumentError drift(st, workers)
            @test_throws message drift(st, workers)
        end
        check_rejected(message, st, ions) do
            step!(st, ions, STEP)
        end
    end
end

# Copy an immutable record with some new values.
function change(record; changes...)
    new, fields = values(changes), Any[]
    for name in fieldnames(typeof(record))
        push!(fields, getfield(isdefined(new, name) ? new : record, name))
    end
    return typeof(record)(fields...)
end

@testset "Every earlier wall step admits two exact source halves" begin
    for T in (Float32, Float64)
        mesh = ToroidalAnnulusGrid((3, 3, 3); R0 = 3, r_inner = 0.5, r_outer = 1, T)
        ions = [ParticleSet{3,T}(18)]
        load_toroidal_annulus_cold!(only(ions), mesh; number_density = 1)
        beta0 = ntuple(_ -> zeros(T, mesh.n), 3)
        st = init!(ToroidalAnnulusHybridPIC(mesh, ions; beta0, particle_boundary = :specular))
        tick = nextfloat(zero(T))
        step!(st, ions, 2tick)
        step!(st, ions, 2tick)
        saved = H._checkpoint_state(st)
        # Three or five ticks require an odd first duration. Four ticks
        # cannot cover three positive material flights, even at rest.
        for (step, ticks) in ((2, 3), (2, 5), (3, 4))
            time = ticks * tick
            r = saved.last_report
            tail = ntuple(i -> getfield(r, i + 2), fieldcount(typeof(r)) - 2)
            last_report = H._TAHMaterialStepReport(time, step, tail...)
            damaged = (; saved..., time, step, last_report)
            @test_throws "cannot advance" H._restore_checkpoint_state!(st, damaged)
            @test isequal(H._checkpoint_state(st), saved)
        end
        @test H._restore_checkpoint_state!(st, saved) === st
        step!(st, ions, 2tick)
        @test st.time == 6tick && st.step == 3
    end
end

@testset "The earlier contacts fit their own budgets and transfers" begin
    st, ions = plasma(STEP; field = 0.0, particle_boundary = :specular, max_wall_contacts = 2)
    function edited(saved; changes...)
        h = saved.material_history
        wall = merge(h.wall, values(changes))
        return (; saved..., material_history = change(h; wall))
    end
    function shifted(saved, delta)
        a, b = saved.material_history.wall.impulse
        return edited(saved; impulse = (a .+ (delta, 0, 0), b))
    end
    message = "completed wall history differs"
    # The first pair reaches the walls in the second interval. Nothing
    # happened earlier, so even a binary impulse must equal the latest one.
    step!(st, ions, STEP / 4)
    step!(st, ions, STEP)
    saved = H._checkpoint_state(st, ions)
    @test saved.material_history.wall.count == saved.last_report.wall.count == (1, 1)
    @test_throws message H._restore_checkpoint_state!(st, ions, shifted(saved, Q(1)))
    @test H._restore_checkpoint_state!(st, ions, saved) === st

    # End before the second pair arrives. Five earlier contacts fit the
    # three-step budget, but the first two intervals can hold only four.
    step!(st, ions, STEP / 8)
    saved = H._checkpoint_state(st, ions)
    @test isempty(saved.last_report.events)
    excess = edited(saved; count = (4, 1))
    @test_throws message H._restore_checkpoint_state!(st, ions, excess)
    third = Q(1) / 3
    @test_throws message H._restore_checkpoint_state!(st, ions, shifted(saved, third))
    # The two edits preserve total energy while falsifying both face energies.
    rounding = saved.material_history.wall.rounding .+ (third, -third)
    damaged = edited(saved; rounding)
    @test_throws "inconsistent at a wall" H._restore_checkpoint_state!(st, ions, damaged)
    @test isequal(H._checkpoint_state(st, ions), saved)
end

@testset "Stationary thermal heat and rounding must each be dyadic" begin
    thermal = (; particle_boundary = :thermal, wall_temperature = (1 / 16, 1 / 32), wall_seed = 7)
    turning = (; thermal..., wall_angular_velocity = (1 / 8, 0.0))
    fixed = (; law = :thermal, temperature = 1 / 32, seed = 7)
    passive = (inner = MIXED.wall_laws.inner, outer = fixed)
    rotating = (inner = (; fixed..., angular_velocity = 0.0), outer = MIXED.wall_laws.outer)
    for (options, side) in (
        (thermal, 1),
        (turning, 2),
        ((; particle_boundary = :mixed, wall_laws = passive), 2),
        ((; particle_boundary = :mixed, wall_laws = rotating), 1),
    )
        st, ions = plasma(STEP; field = 0.0, options...)
        if options != thermal
            # An oblique hit on the other face can give rotating or restitution
            # heat an odd denominator through the wall anchor.
            other = only(c for c in CONTACTS if c.step == 1 && c.face != side)
            ions[2].v[1][other.marker] = 1 / 8
            init!(st, ions)
        end
        step!(st, ions, STEP)
        step!(st, ions, STEP)
        saved = H._checkpoint_state(st, ions)
        history = saved.material_history
        @test history.wall.count[side] > saved.last_report.wall.count[side]
        @test H._restore_checkpoint_state!(st, ions, saved) === st

        # Preserve each face's energy and the transfer in the latest interval.
        shift = ntuple(i -> i == side ? Q(1) / 3 : Q(0), 2)
        corrupt(w) = (; w..., heat = w.heat .+ shift, rounding = w.rounding .- shift)
        altered = change(history; wall = corrupt(history.wall))
        if hasproperty(history, :opening_wall)
            altered = change(altered; opening_wall = corrupt(history.opening_wall))
        end
        damaged = (; saved..., material_history = altered)
        message = "stationary thermal heat and rounding must be dyadic"
        @test_throws message H._restore_checkpoint_state!(st, ions, damaged)
        @test isequal(H._checkpoint_state(st, ions), saved)
    end

    # A tracer contributes nothing to the ledger. Check its contact before
    # multiplying by weight. The marker mass of three cannot cancel a fifth.
    st, ions = plasma(STEP; field = 0.0, tracers = true, thermal...)
    step!(st, ions, STEP)
    event = first(st.last_report.events)
    @test iszero(ions[event.population].weight[event.marker])
    delta = Q(1) / 5
    work = event.contact.specific_velocity_rounding_work - delta
    contact = change(event.contact; specific_velocity_rounding_work = work)
    heat = event.specific_ion_heat + delta
    st.last_report.events[1] = change(event; contact, specific_ion_heat = heat)
    @test_throws "stationary thermal contact heat must be dyadic" step!(st, ions, 0.0)
end

@testset "A wall receipt that was changed by hand is refused" begin
    start, passive, elastic = mixed(), plasma(STEP; PASSIVE...), plasma(STEP; ELASTIC...)
    run = deepcopy(start)
    for (st, species) in (run, passive, elastic)
        step!(st, species, STEP)
        # Reconstruct each face's energy directly from the stored velocities,
        # including the repeated contacts and rotating thermal return.
        kinetic = zeros(Q, 2)
        for event in st.last_report.events
            p, hit = species[event.population], event.contact
            mass = Q(p.m) * Q(p.weight[event.marker])
            before = sum(abs2, map(Q, hit.incoming_velocity))
            after = sum(abs2, map(Q, hit.outgoing_velocity))
            kinetic[hit.face] += mass * (after - before) / 2
        end
        @test H._tah_face_energies(st.material.history.wall) == Tuple(kinetic)
    end
    @test run[1].last_report.wall.count == (2, 2)
    contacts = run[1].last_report.events
    @test [e.marker for e in contacts] == [3, 3, 1, 18]
    # Equal receipts are one element of a set.
    @test length(Set([contacts; deepcopy(contacts)])) == 4

    phases(st) = st.material.history.phases
    events(st) = st.last_report.events
    history!(st; changes...) = st.material.history = change(st.material.history; changes...)
    wall!(st; changes...) = history!(st; wall = merge(st.material.history.wall, values(changes)))
    report!(st; changes...) = st.last_report = change(st.last_report; changes...)
    event!(st, i; changes...) = events(st)[i] = change(events(st)[i]; changes...)
    contact!(st, i; changes...) = event!(st, i; contact = change(events(st)[i].contact; changes...))
    # The first of the four stages of the first half step.
    function stage!(st; changes...)
        first_half, second_half = st.last_report.stages
        changed = change(first_half[1]; changes...)
        report!(st; stages = ((changed, first_half[2:4]...), second_half))
    end
    function hotter!(st)
        (; heat, rounding) = st.material.history.wall
        wall!(st; heat = heat .+ (1, 0), rounding = rounding .- (1, 0))
    end
    turned(st, axial) = st.material.history.axial_impulse .+ axial
    opening(st) = st.material.history.opening_wall
    changes = (
        run => "lacks its ordered Cartesian positions" => st -> st.material.history = nothing,
        run => "material marker count differs" => st -> pop!(phases(st)[1]),
        run =>
            "logical view differs from its Cartesian" =>
                st -> phases(st)[1][1] = change(phases(st)[1][1]; wall = :inner),
        run => "phase and marker view differ" => st -> phases(st)[1][1] = phases(st)[1][2],
        run => "step phase or primary reservoirs differ" => st -> report!(st; step = 2),
        run => "source stage duration differs" => st -> stage!(st; dt = STEP / 4),
        run => "inconsistent source/work/admission" => st -> stage!(st; lorentz_defect = 1),
        run =>
            "material endpoint duration differs" =>
                st -> report!(st; endpoint = change(st.last_endpoint; dt = STEP / 2)),
        run => "complete-step work receipt differs" => st -> report!(st; controller_work = 1),
        run =>
            "event count exceeds its contact budget" => st -> push!(events(st), events(st)[4]),
        run => "contains an unset event" => st -> report!(st; events = similar(events(st))),
        run => "event marker slot differs" => st -> event!(st, 1; marker = 19),
        run => "event phase or anchor receipt is invalid" => st -> reverse!(events(st)),
        run =>
            "event phase or anchor receipt is invalid" =>
                st -> contact!(st, 1; anchor_displacement = (Q(1), Q(0), Q(0))),
        run => "contact heat is nonfinite" => st -> event!(st, 1; specific_ion_heat = 1 // 0),
        run => "heat must match a passive wall" => st -> event!(st, 1; specific_ion_heat = 0),
        passive =>
            "heat must match a passive wall" => st -> event!(st, 1; specific_ion_heat = 0),
        elastic =>
            "heat must match a passive wall" => st -> event!(st, 2; specific_ion_heat = 1),
        elastic =>
            "specular contact must have zero heat" =>
                st -> event!(st, 1; specific_ion_heat = 1),
        run =>
            "impulse or kinetic receipt differs" =>
                st -> contact!(st, 1; specific_velocity_rounding_work = 1),
        run =>
            "synchronous energy ledger is inconsistent" =>
                st -> wall!(st; mechanical = st.material.history.wall.mechanical .+ (0, Q(1) / 7)),
        run => "stationary heat differs from its face law" => hotter!,
        passive => "stationary heat differs from its face law" => hotter!,
        run => "completed wall history differs" => st -> wall!(st; count = (3, 2)),
        (
            run =>
                "opening receipt differs" =>
                    st -> history!(st; opening_wall = (; opening(st)..., count)) for
            count in ((-1, 0), (1, 0))
        )...,
        run =>
            "opening reaction has no recorded contacts" =>
                st -> history!(st; opening_axial_impulse = (Q(1), Q(0))),
        run =>
            "axial reaction or mechanical work differs" =>
                st -> history!(st; axial_impulse = turned(st, (0, 1))),
        run =>
            "do not close the cumulative mixed wall" =>
                st -> history!(st; axial_impulse = turned(st, (1, 0))),
        start => "phase carries wall work" => st -> wall!(st; count = (1, 0)),
        start =>
            "phase carries axial reaction" =>
                st -> history!(st; axial_impulse = turned(st, (1, 0))),
    )
    for (origin, (message, change!)) in changes
        st, ions = deepcopy(origin)
        change!(st)
        @test_throws message step!(st, ions, STEP)
    end
    @test_throws "source halves require exactly" step!(deepcopy(start)..., nextfloat(0.0))

    # A loaded state repeats its last flights.
    state = H._checkpoint_state(run...)
    function moved!(s)
        phase = s.material_history.phases[2][1]
        position = phase.position .+ (Q(1, big(10)^30), 0, 0)
        s.material_history.phases[2][1] = change(phase; position)
        return s
    end
    function delayed!(s)
        event = s.last_report.events[1]
        exact_contact_time = event.contact.exact_contact_time .+ (0, Q(1, big(10)^30))
        contact = change(event.contact; exact_contact_time)
        s.last_report.events[1] = change(event; contact)
        return s
    end
    function unset!(s)
        s.material_history.phases[1] = similar(s.material_history.phases[1])
        return s
    end
    unset(s) = change(s.material_history; phases = similar(s.material_history.phases))
    damages = (
        "checkpoint material phase differs" => s -> merge(s, (; material_history = nothing)),
        "material population is unset" => s -> merge(s, (; material_history = unset(s))),
        "material marker is unset" => unset!,
        "does not reproduce its Cartesian endpoint" => moved!,
        "differs from its physical contact replay" => delayed!,
    )
    for (message, damage) in damages
        damaged = damage(deepcopy(state))
        @test_throws message H._restore_checkpoint_state!(run..., damaged)
    end
end
