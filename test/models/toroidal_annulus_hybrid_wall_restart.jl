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

# Copy an immutable record with some new values.
function change(record; changes...)
    new, fields = values(changes), Any[]
    for name in fieldnames(typeof(record))
        push!(fields, getfield(isdefined(new, name) ? new : record, name))
    end
    return typeof(record)(fields...)
end

@testset "A wall receipt that was changed by hand is refused" begin
    start, passive, elastic = mixed(), plasma(STEP; PASSIVE...), plasma(STEP; ELASTIC...)
    run = deepcopy(start)
    for model in (run, passive, elastic)
        step!(model..., STEP)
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
