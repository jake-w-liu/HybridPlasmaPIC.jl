# Ions between the walls of the toroidal annulus. The fields act in two half steps, and between
# them the ions fly freely from contact to contact. test/models/toroidal_annulus_walls.jl checks
# single flights and the wall laws in general positions.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing. Loops avoid compiled code for
# each type of record.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# In this section the highest points of both walls have the major radius 3.
const SHAPE = (;
    elongation = 1.5,
    Z0 = 0.5,
    vertical_shift = 0.25,
    radial_shift = -0.25,
    triangularity = 0.25,
)
# One point of each wall, a quarter turn apart.
const TOPS = ([3, 0, 11 // 8], [0, 3, 9 // 4])
const SPEED = 7 / 8

# Four ions of the second population fly up or down to these points. The first and the last one
# arrive in the middle of the first step, the other two in the middle of the second step.
const CONTACTS = (
    (; marker = 1, face = 1, step = 1),
    (; marker = 2, face = 1, step = 2),
    (; marker = 29, face = 2, step = 2),
    (; marker = 30, face = 2, step = 1),
)

# The flux of a uniform vertical magnetic field.
function vertical_flux(mesh, field)
    rings = H._tah_ring_geometry(mesh)
    frames = H._tah_node_frames(mesh, rings)
    beta = (zeros(3, 5, 3), zeros(3, 5, 3), zeros(3, 5, 3))
    for node in CartesianIndices(mesh.n), c = 1:3
        beta[c][node] = rings[node[1], node[2]].J * frames[node].dual[c][3] * Q(field)
    end
    return beta
end

# Without a field the model starts in its vacuum field, and without options it has no pressure
# and cold reservoirs.
function plasma(h; field = nothing, tracers = false, runner = false, options...)
    mesh = ToroidalAnnulusGrid((3, 5, 3); R0 = 3.0, r_inner = 0.5, r_outer = 1.0, SHAPE...)
    ions = [ParticleSet{3,Float64}(30; q = k, m = 2k - 1) for k = 1:2]
    for (k, p) in enumerate(ions)
        load_toroidal_annulus_cold!(p, mesh; number_density = 1 / k)
        p.id .= 100k .+ (1:30)
    end
    function start!(p, marker, radius, turn, speed)
        foreach(d -> p.x[d][marker] = (radius, 0.25, turn)[d], 1:3)
        foreach(d -> p.v[d][marker] = (0.0, 0.0, speed)[d], 1:3)
    end
    if tracers
        ions[2].weight .= 0
        foreach(c -> ions[2].v[c] .= cos.((c + 2) .* (1:30)) ./ 8, 1:3)
    end
    for (; marker, face, step) in CONTACTS
        # The height changes by 7/4 of the radius, so this distance takes the time (step - 1/2)*h.
        distance = (step - 1 / 2) * h / 2
        place = face == 1 ? (distance, 0.0, -SPEED) : (0.5 - distance, 0.25, SPEED)
        start!(ions[2], marker, place...)
    end
    if runner
        # This ion without weight leaves the inner wall at once. It loses half of its speed there
        # and reaches the outer wall after h/2.
        ions[1].weight[3] = 0
        start!(ions[1], 3, 0.0, 0.0, -7 / 2h)
    end
    beta0 = field === nothing ? nothing : vertical_flux(mesh, field)
    return init!(ToroidalAnnulusHybridPIC(mesh, ions; beta0, options...), ions), ions
end

const HOT = (; temperature = 1 / 16, seed = UInt64(7), omega = 1 / 8)
const COLD = (; temperature = 1 / 32, seed = UInt64(7), omega = -1 / 4)
const MIXED = (;
    particle_boundary = :mixed,
    wall_laws = (
        inner = (law = :restitution, coefficient = 0.5),
        outer = (law = :thermal, temperature = 1 / 32, seed = 7, angular_velocity = -1 / 4),
    ),
)
const ELASTIC = (;
    particle_boundary = :mixed,
    wall_laws = (inner = :specular, outer = (law = :restitution, coefficient = 1.0)),
)
const PASSIVE = (; particle_boundary = :restitution, wall_restitution = (0.5, 0.75))
const THERMAL = (;
    particle_boundary = :thermal,
    wall_temperature = (1 / 16, 1 / 32),
    wall_seed = 7,
    wall_angular_velocity = (1 / 8, -1 / 4),
)
const TWIN = (; particle_boundary = :mixed, wall_laws = (inner = :specular, outer = :specular))
# The last entry is the part of the schema number that names the walls.
const LAWS = (
    ("Specular", (; particle_boundary = :specular), ((; e = 1), (; e = 1)), 4),
    ("Passive", PASSIVE, ((; e = 1 // 2), (; e = 3 // 4)), 16),
    ("Rotating thermal", THERMAL, (HOT, COLD), 12),
    ("Mixed", MIXED, ((; e = 1 // 2), COLD), 24),
    ("Elastic", ELASTIC, ((; e = 1), (; e = 1)), 20),
    ("Twin specular", TWIN, ((; e = 1), (; e = 1)), 20),
)

# An ion meets a highest point head-on. Return its velocity after the contact, and the heat and
# the work that it takes from the wall per mass.
function reflect(wall, ions, (; marker, face, step))
    s, inward = Q(SPEED), face == 1 ? 1 : -1
    haskey(wall, :e) && return [0, 0, inward * wall.e * s], (wall.e^2 - 1) * s^2 / 2, Q(0)
    key = (; mass = Q(3), step, population = 2, marker, id = ions[2].id[marker])
    normal, (toroidal, poloidal), energy =
        H._tah_thermal_lanes(wall.temperature, wall.seed, key, face, 1)
    # The wall moves with this speed about the z axis. It drags the ion and works on it.
    speed = 3 * Q(wall.omega)
    along, across = Q(Float64(toroidal + speed)), inward * poloidal
    tangent = face == 1 ? [across, along] : [-along, across]
    return [tangent; inward * normal], energy - (s^2 + speed^2) / 2, speed * along
end

@testset "$name walls book momentum and energy" for (name, options, walls, schema) in LAWS
    h = 1 / 4
    st, ions = plasma(h; field = 0.0, options...)
    p = ions[2]
    # The elongated section with a radial shift and a triangularity has the number 5827.
    @test H._tah_checkpoint_schema(st) == 5827 + schema
    step!(st, ions, h)
    first_wall = getfield(toroidal_annulus_diagnostics(st, ions), :material).last_wall
    step!(st, ions, h)
    # Each law has its own type of diagnostics, and `d.energy` would be compiled for all of them.
    d = toroidal_annulus_diagnostics(st, ions)
    energy, material = getfield(d, :energy), getfield(d, :material)
    (; phases, last_wall, cumulative_wall, wall_heat, charge_before_density_rounding) = material
    heats, works, spins = Q(0), Q(0), zeros(Q, 2, 2)
    for contact in CONTACTS
        (; marker, face, step) = contact
        v, heat, work = reflect(walls[face], ions, contact)
        mass = 3 * Q(p.weight[marker])
        @test [Q(p.v[c][marker]) for c = 1:3] == v
        # Without fields the ion moves on along a straight line.
        @test [phases[2][marker].position...] == TOPS[face] + Q((2.5 - step) * h) * v
        wall = step == 1 ? first_wall : last_wall
        @test wall.count[face] == 1
        impulse = mass * (Q[0, 0, face == 1 ? -SPEED : SPEED] - v)
        @test [wall.impulse[face]...] == impulse
        spins[face, step] = TOPS[face][1] * impulse[2] - TOPS[face][2] * impulse[1]
        haskey(wall, :heat) && @test wall.heat[face] == mass * heat
        haskey(wall, :mechanical) && @test wall.mechanical[face] == mass * work
        @test abs(wall.rounding[face]) < 1e-16
        heats += mass * heat
        works += mass * work
    end
    if haskey(material, :last_axial_wall_impulse)
        @test [material.last_axial_wall_impulse...] == spins[:, 2]
        @test [material.cumulative_axial_wall_impulse...] == spins[:, 1] + spins[:, 2]
    end
    @test cumulative_wall.count == (2, 2)
    @test cumulative_wall.impulse == map(.+, first_wall.impulse, last_wall.impulse)
    @test wall_heat == -heats
    gained = energy.total - getfield(d, :initial_energy)
    @test gained == heats + works + sum(cumulative_wall.rounding)
    @test getfield(d, :accounting_defect) == 0
    @test charge_before_density_rounding == sum(getfield(d, :charge))
end

@testset "The ions fly between two half turns about the field" begin
    h = 1 / 4
    st, ions = plasma(h; field = 2.0, tracers = true, div_atol = 1.0, MIXED...)
    p = ions[2]
    places() = stack(phase -> Float64[phase.position...], st.material.history.phases[2])
    start, v = places(), stack(p.v; dims = 1)
    step!(st, ions, h)
    # The charge 2 and the mass 3 turn vx + i*vy by the angle -4/3 in unit time.
    z = -4im / 3 * h / 2
    turn = 1 + z + z^2 / 2 + z^3 / 6 + z^4 / 24
    flying = turn * (v[1, :] + im * v[2, :])
    turned = turn * flying
    free = 2:29
    moved = start + h * [real(flying)'; imag(flying)'; v[3, :]']
    @test places()[:, free] ≈ moved[:, free] rtol = 1e-14
    after = [real(turned)'; imag(turned)'; v[3, :]']
    @test stack(p.v; dims = 1)[:, free] ≈ after[:, free] rtol = 1e-14
    # The wall sends one ion back in the middle of its flight, and the field turns it afterwards.
    vx, vy, vz = reflect(COLD, ions, last(CONTACTS))[1]
    sent = turn * ComplexF64(vx + im * vy)
    @test [p.v[c][30] for c = 1:3] ≈ [real(sent), imag(sent), vz] rtol = 1e-14
end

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
    start, elastic = mixed(), plasma(STEP; ELASTIC...)
    run = deepcopy(start)
    step!(run..., STEP)
    step!(elastic..., STEP)
    @test run[1].last_report.wall.count == (2, 2)
    @test [e.marker for e in run[1].last_report.events] == [3, 3, 1, 30]

    phases(st) = st.material.history.phases
    events(st) = st.last_report.events
    history!(st; changes...) = st.material.history = change(st.material.history; changes...)
    wall!(st; changes...) =
        history!(st; wall = merge(st.material.history.wall, values(changes)))
    report!(st; changes...) = st.last_report = change(st.last_report; changes...)
    event!(st, i; changes...) = events(st)[i] = change(events(st)[i]; changes...)
    contact!(st, i; changes...) =
        event!(st, i; contact = change(events(st)[i].contact; changes...))
    function late!(st)
        stages = st.last_report.stages
        late = change(stages[1][1]; dt = STEP / 4)
        report!(st; stages = ((late, stages[1][2:4]...), stages[2]))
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
        run => "logical view differs from its Cartesian" =>
            st -> phases(st)[1][1] = change(phases(st)[1][1]; wall = :inner),
        run => "phase and marker view differ" => st -> phases(st)[1][1] = phases(st)[1][2],
        run => "step phase or primary reservoirs differ" => st -> report!(st; step = 2),
        run => "source stage duration differs" => late!,
        run => "material endpoint duration differs" =>
            st -> report!(st; endpoint = change(st.last_endpoint; dt = STEP / 2)),
        run => "complete-step work receipt differs" => st -> report!(st; outward_work = 1),
        run => "event count exceeds its contact budget" => st -> push!(events(st), events(st)[4]),
        run => "contains an unset event" => st -> report!(st; events = similar(events(st))),
        run => "event marker slot differs" => st -> event!(st, 1; marker = 31),
        run => "event phase or anchor receipt is invalid" => st -> reverse!(events(st)),
        run => "contact heat is nonfinite" => st -> event!(st, 1; specific_ion_heat = 1 // 0),
        run => "heat must match a passive wall" => st -> event!(st, 1; specific_ion_heat = 0),
        elastic => "heat must match a passive wall" => st -> event!(st, 2; specific_ion_heat = 1),
        elastic => "specular contact must have zero heat" =>
            st -> event!(st, 1; specific_ion_heat = 1),
        run => "impulse or kinetic receipt differs" =>
            st -> contact!(st, 1; specific_velocity_rounding_work = 1),
        run => "stationary heat differs from its face law" => hotter!,
        run => "completed wall history differs" => st -> wall!(st; count = (3, 2)),
        run => "opening receipt differs" =>
            st -> history!(st; opening_wall = (; opening(st)..., count = (-1, 0))),
        run => "opening reaction has no recorded contacts" =>
            st -> history!(st; opening_axial_impulse = (Q(1), Q(0))),
        run => "axial reaction or mechanical work differs" =>
            st -> history!(st; axial_impulse = turned(st, (0, 1))),
        run => "do not close the cumulative mixed wall" =>
            st -> history!(st; axial_impulse = turned(st, (1, 0))),
        start => "phase carries wall work" => st -> wall!(st; count = (1, 0)),
        start => "phase carries axial reaction" =>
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

@testset "A state fits only equal walls" begin
    heat = (; THERMAL..., wall_angular_velocity = nothing)
    laws(; options...) = (; MIXED..., wall_laws = merge(MIXED.wall_laws, values(options)))
    policies = (
        (;),
        (; particle_boundary = :specular),
        (; particle_boundary = :specular, max_wall_contacts = 5),
        PASSIVE,
        (; PASSIVE..., wall_restitution = (0.75, 0.5)),
        heat,
        (; heat..., wall_temperature = (1 / 32, 1 / 16)),
        (; heat..., wall_seed = 8),
        THERMAL,
        (; THERMAL..., wall_angular_velocity = (-1 / 4, 1 / 8)),
        MIXED,
        laws(; inner = :specular),
        laws(; outer = (; MIXED.wall_laws.outer..., seed = 8)),
        ELASTIC,
        TWIN,
    )
    settings = Any[]
    foreach(options -> push!(settings, first(plasma(STEP; options...))._configuration), policies)
    @test allunique(settings)
end
