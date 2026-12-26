# Single advances of the open Hall model on 4 ranks, and steps that fail on one of them.
using HybridPlasmaPIC, Test, Main.TestSupport
include("../support/pencil_fields.jl")
include("../support/pencil_particles.jl")
include("../support/pencil_mixed_hall.jl")
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const STEP = 1 / 32
const COLD, WARM = IsothermalElectrons(0.3), EvolvingElectrons(3 / 2)

# The heat flux through the lower wall depends on time. The bath at the upper wall starts with the
# energy 0.5 x 0.4 and keeps the heat that it receives.
const FINITE = (coefficient = 0.1, temperature = 0.4, heat_capacity = 0.5)
heat(intercept, slope; bath...) =
    (; electron_thermal_bath = ((; outward_flux = (; intercept, slope)), (; FINITE..., bath...)))
opening(time, received) = (source_time = time, bath_energy = (nothing, 0.2 + received))

# At the coarsest level the serial model makes two advances of half a step.
@testset "Single advances with $(nameof(typeof(closure)))" for (closure, laws) in (
    (COLD, (targets = ((0.5, 0.7), (0.6, 0.8)), sat_speeds = (0.5, 0.25))),
    (WARM, heat(0.01, -0.5)),
)
    evolving = closure === WARM
    gates = evolving ? (field_rtol = 0.5, pressure_rtol = 0.5) : (; field_rtol = 0.5)
    st, species = whole(PLANE, closure; laws..., gates..., max_levels = 0)
    sim = divided(PLANE, closure; laws...)
    op, physics = sim.op, HybridModel(closure; nfloor = FLOOR)
    inflow = evolving ? INFLOW : (;)
    work = distributed_mixed_hall_step_workspace(op; laws..., inflow...)
    vector() = ntuple(_ -> distributed_field(op), 3)
    blank() = evolving ? (vector(), distributed_field(op)) : (vector(),)
    advance!(out, input, n, ui, h; options...) =
        advance_mixed_hall_field!(out..., input..., n, ui, physics, op, work, h; options...)

    (; B, pe, n, ui) = st.fields
    density, flow = only(owned((n,), op)), owned(ui, op)
    start = evolving ? (owned(B, op), only(owned((pe,), op))) : (owned(B, op),)
    fields, times = blank(), evolving ? opening(0, 0) : (;)
    former = advance!(fields, start, density, flow, STEP / 2; times...)
    evolving && (times = opening(STEP / 2, former.thermal.boundary_heat.ideal_outward[2]))
    # The second advance replaces its input.
    latter = advance!(fields, fields, density, flow, STEP / 2; times...)
    step!(st, species, STEP)
    @test st.last_report.level == 0
    @test field_error(st.fields.B, fields[1]) <= 1e-13
    evolving && @test field_error((st.fields.pe,), (fields[2],)) <= 1e-13
    ledger = H._open_hall_field_add(former.field, latter.field)
    @test gap((st.last_report.field,) => (ledger,)) <= 1e-12

    # Without a controller the model makes one advance of the whole step.
    (; B, pe, n, ui) = mixed_hall_pic_state(sim).fields
    times = evolving ? opening(0, 0) : (;)
    report = advance!(fields, evolving ? (B, pe) : (B,), n, ui, STEP; times...)
    step!(sim, STEP)
    state = mixed_hall_pic_state(sim)
    @test map(parent, state.fields.B) == map(parent, fields[1])
    evolving && @test parent(state.fields.pe) == parent(fields[2])
    @test gap((report,) => (state.report.field,)) == 0
end

# In one interval the conduction must not take more heat from a node than the node holds.
@testset "The longest interval of conduction, thin node $node" for node in ((1, 2), (4, 3))
    op, κ = distributed_mixed_shock_operators(PLANE...), (0.5, 0.25)
    work = distributed_mixed_hall_step_workspace(op; electron_conductivity = κ, INFLOW...)
    n = ones(op.n)
    n[node...] = 0.5
    uniform = map(value -> fill(value, op.n), (0, 0.5, 0.7, 0.3))
    start = owned((uniform..., n), op)
    vector() = ntuple(_ -> distributed_field(op), 3)
    out, ui = (vector(), distributed_field(op)), vector()
    physics = HybridModel(WARM; nfloor = FLOOR)
    advance!(h) =
        advance_mixed_hall_field!(out..., start[1:3], start[4:5]..., ui, physics, op, work, h)
    longest = 0.5 / ((WARM.γ - 1) * sum(2 .* κ ./ op.dx .^ 2))
    @test advance!(0.99longest) isa NamedTuple
    @test_throws on_rank(1, "heat exchange exceeds its explicit timestep") advance!(1.01longest)
end

# In the first case the heat flux at the lower wall changes its sign in the middle of the step. The
# first stage of the whole step takes 0.13 from the pressure there, which one node of rank 1 does
# not have. In the second case the bath is so small that it follows the plasma within the step.
const DIP = [(i, j) == (1, 3) ? 0.1 : 0.35 for i = 1:7, j = 1:6]
@testset "A first trial that fails because of $reason" for (reason, message, laws) in (
    (
        "pressure_positivity",
        on_rank(1, "pressure must be finite and positive"),
        (; pressure = DIP, heat(4.16, -266.24)...),
    ),
    (
        "explicit_heat_bound",
        "finite bath face 2 exceeds its explicit timestep bound",
        (; pressure = DIP .+ 0.1, heat(0.01, -0.5; heat_capacity = 0.01)...),
    ),
)
    gates = (field_rtol = 1e-2, pressure_rtol = 0.1)
    for (message, options) in
        (message => (;), ["rejected level 0 (trial_limit)", reason] => (; max_levels = 0, gates...))
        sim = divided(PLANE, WARM; laws..., options...)
        before = contents(mixed_hall_pic_state(sim))
        @test_throws message step!(sim, STEP)
        @test isempty(differences(contents(mixed_hall_pic_state(sim)), before))
    end
    st, species = whole(PLANE, WARM; laws..., gates..., max_levels = 2)
    sim = divided(PLANE, WARM; laws..., gates..., max_levels = 2)
    step!(st, species, STEP)
    step!(sim, STEP)
    @test st.last_report.level == mixed_hall_pic_state(sim).report.field.controller.level == 1
    @test all(<=(1e-13), errors(sim, st, species))
end

# The whole step and its two halves differ too much in the pressure or in the energy of the bath.
# This bath loses the part exp(-0.9) of its excess temperature in one step.
const SMALL = (temperature = 4.0, heat_capacity = 0.0146)
@testset "The last level fails because of its $name" for (name, laws) in (
    (:pressure_error, (; pressure_rtol = 1e-9)),
    (:bath_error, (; pressure_rtol = 2e-3, heat(0.01, -0.5; SMALL...)...)),
)
    options = (; field_rtol = 1e-2, laws..., max_levels = 0)
    st, species = whole(PLANE, WARM; options...)
    sim = divided(PLANE, WARM; options...)
    details = map((() -> step!(st, species, STEP), () -> step!(sim, STEP))) do advance
        try
            advance()
            (;)
        catch err
            err isa OpenHallControllerError || rethrow()
            err.detail
        end
    end
    @test all(detail -> haskey(detail, name), details)
    @test gap(details[1:1] => details[2:2]) <= 1e-12
    # Half of the shortest step is not a normal number.
    @test_throws "rejected level 0 (duration)" step!(sim, 2floatmin())
end

@testset "All ranks try again or none" begin
    vote(mine, others) = EXT._mixed_pencil_trial_failure(faulty(mine, others), MPI.COMM_WORLD)
    rejected = H._OpenHallRetry(:affine_range, "node 5")
    elsewhere = ErrorException("stage failed on another rank")
    @test vote(rejected, elsewhere) == (reason = :affine_range, failure = "node 5")
    gate = H.MixedHallProjectionError("energy gate", nothing)
    @test vote(gate, elsewhere) == (reason = :projection, failure = "energy gate")
    @test vote(ArgumentError("invalid"), rejected) === nothing
end

@testset "Ions whose momenta cancel" begin
    # Each second ion has the place of the one before it and moves in the opposite direction. Then
    # rounded sums cannot tell the momentum, and the exact ones give zero. The first pair rests.
    ions = bounded_plasma(PLANE)
    for ps in ions, a in (ps.x..., ps.weight)
        a[2:2:end] .= a[1:2:end]
    end
    for ps in ions, v in ps.v
        v[1] = 0
        v[2:2:end] .= .-v[1:2:end]
    end
    st, _ = whole(PLANE, COLD; ions, max_levels = 0)
    fields = mixed_hall_pic_state(divided(PLANE, COLD; ions)).fields
    @test all(u -> all(iszero, parent(u)), fields.ui)
    @test largest_error(st.fields.n, fields.n) == 0
end

@testset "Advances that are refused" begin
    op, other = (distributed_mixed_shock_operators(PLANE...) for _ = 1:2)
    flat(value) = fill!(distributed_field(op), value)
    vector(x = 0, y = 0, z = 0) = map(flat, (x, y, z))
    workspace(op = op; laws...) = distributed_mixed_hall_step_workspace(op; laws...)
    refused(message, laws; others...) =
        at_fault(message, () -> workspace(; faulty(laws, (;))..., others...))
    inflow(pressures) = (; electron_inflow_pressure = pressures)
    flux(faces) = (; electron_outward_heat_flux = faces)
    conductivity(κ) = (; electron_conductivity = κ)
    thermostat = (; electron_temperature_relaxation = (rate = 1, temperature = 1))
    check_inputs(
        refused("specular_faces must be", (; specular_faces = (true, 0)); INFLOW...),
        refused("boundary heat requires electron inflow", flux((0.1, 0))),
        refused("conduction requires electron inflow", conductivity(0.1)),
        refused("thermostat requires electron inflow", thermostat),
        refused("two strictly positive finite", inflow((0.3, 0.0))),
        refused("two strictly positive finite", inflow((Inf, 0.2))),
        refused("grid-precision pressures", inflow((0.3f0, 0.2f0))),
        refused("a (low, high) real pair", flux(0.1); INFLOW...),
        refused("one electron heat law per face", flux((0.1, 0)); INFLOW..., heat(1, 1)...),
        refused("one coefficient per spatial axis", conductivity((1, 1, 1)); INFLOW...),
        refused("configuration differs", conductivity(0.1); INFLOW...),
    )

    cold, warm, foreign = workspace(), workspace(; INFLOW..., heat(1, 1)...), workspace(other)
    ideal(closure = COLD; options...) = HybridModel(closure; nfloor = FLOOR, options...)
    out, pe_out = vector(1, 2, 3), flat(4)
    magnetic(;
        B = vector(),
        n = flat(1),
        ui = vector(),
        physics = ideal(),
        work = cold,
        dt = STEP,
    ) = () -> advance_mixed_hall_field!(out, B, n, ui, physics, op, work, dt)
    thermal(;
        pe = flat(1),
        ui = vector(),
        physics = ideal(WARM),
        work = warm,
        dt = STEP,
        times...,
    ) =
        () -> advance_mixed_hall_field!(
            out,
            pe_out,
            vector(),
            pe,
            flat(1),
            ui,
            physics,
            op,
            work,
            dt;
            opening(0, 0)...,
            times...,
        )
    started(time) = thermal(source_time = faulty(time, 0))
    holding(energy) = thermal(bath_energy = faulty(energy, (nothing, 0.2)))
    unlimited = workspace(; INFLOW...)
    reflecting = workspace(; INFLOW..., heat(1, 1)..., specular_faces = (true, false))
    wind = (fill_cells!(cell -> 1e300 * cell[1], flat(0)), flat(0), flat(0))
    check_inputs(
        at_fault("must belong to this operator", magnetic(work = faulty(foreign, cold))),
        at_fault("must belong to this operator", magnetic(work = faulty(nothing, cold))),
        at_fault("requires a HybridModel", magnetic(physics = faulty(COLD, ideal()))),
        at_fault("grid-precision isothermal", magnetic(physics = faulty(ideal(WARM), ideal()))),
        at_fault("isothermal scratch", magnetic(work = faulty(warm, cold))),
        at_fault("EvolvingElectrons", thermal(physics = faulty(ideal(), ideal(WARM)))),
        at_fault("inflow pressures", thermal(work = faulty(cold, warm))),
        at_fault("configuration differs", thermal(work = faulty(reflecting, warm))),
        at_fault("η=ηH=de2=0", magnetic(physics = faulty(ideal(; η = 0.1), ideal()))),
        at_fault("dt must be real", magnetic(dt = faulty("1", STEP))),
        at_fault("dt must be finite and positive", magnetic(dt = faulty(0, STEP))),
        at_fault("requires an opening source_time", started(nothing)),
        at_fault("source_time must be finite and nonnegative", started(-1)),
        at_fault("source_time must be finite and nonnegative", started(Inf)),
        at_fault("source_time must be finite and nonnegative", started("0")),
        at_fault("a tuple of 3", magnetic(B = faulty(vector()[1:2], vector()))),
        at_fault("density must be at least nfloor", magnetic(n = flat(faulty(FLOOR / 2, 1)))),
        at_fault("pressure must be strictly positive", thermal(pe = flat(faulty(0, 1)))),
        at_fault("a (low, high) opening energy pair", holding(nothing)),
        at_fault("need a nothing energy slot", holding((0.2, 0.2))),
        at_fault("energy must be positive and finite", holding((nothing, 0))),
        at_fault("energy must be positive and finite", holding((nothing, Inf))),
        at_fault(
            "requires a finite Robin face",
            thermal(; work = unlimited, bath_energy = faulty((nothing, 0.2), nothing)),
        ),
        # The capacity of the bath limits the interval to 1.19, and that of the plasma to 5.
        at_fault("finite bath face 2 exceeds", thermal(dt = faulty(1.25, STEP))),
        at_fault("heat exchange exceeds its explicit", thermal(dt = faulty(6, STEP))),
        # All these numbers are allowed, but a stage of the step leaves the range of Float64.
        "RK field is outside grid range" => magnetic(B = vector(0, 0, 1), ui = wind, dt = 1e20),
        "pressure flux exceeds grid range" => thermal(pe = flat(1e300), ui = vector(1e10)),
        "bath_rate_range failed at owned index" =>
            thermal(work = workspace(; INFLOW..., heat(1e308, 1)...)),
    )
    @test map(a -> unique(parent(a)), (out..., pe_out)) == ([1], [2], [3], [4])
end
