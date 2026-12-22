# Single advances of the open Hall model on 4 ranks, and steps that fail on one of them.
using HybridPlasmaPIC, Test, Main.TestSupport
include("../support/pencil_fields.jl")
include("../support/pencil_particles.jl")
include("../support/pencil_mixed_hall.jl")
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const STEP = 1 / 32
const COLD, WARM = IsothermalElectrons(0.3), EvolvingElectrons(3 / 2)
affine(intercept, slope) = (; outward_flux = (; intercept, slope))

# A bath of finite capacity starts with the energy 0.5 x 0.4 and keeps the heat that it receives.
const FINITE = (coefficient = 0.1, temperature = 0.4, heat_capacity = 0.5)
opening(time, received) = (source_time = time, bath_energy = (nothing, 0.2 + received))

# At the coarsest level the serial model makes two advances of half a step.
@testset "Single advances with $(nameof(typeof(closure)))" for (grid, closure, laws) in (
    (PLANE, COLD, (targets = ((0.5, 0.7), (0.6, 0.8)), sat_speeds = (0.5, 0.25))),
    (BOX, WARM, (; electron_thermal_bath = (affine(0.01, -0.5), FINITE))),
)
    evolving = closure === WARM
    gates = evolving ? (field_rtol = 0.5, pressure_rtol = 0.5) : (; field_rtol = 0.5)
    st, species = whole(grid, closure; laws..., gates..., max_levels = 0)
    sim = divided(grid, closure; laws...)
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

@testset "A trial that fails on one rank" begin
    # The heat flux at the lower wall changes its sign in the middle of the step. The first stage of
    # the whole step takes 0.13 from the pressure there, which one node of rank 1 does not have.
    pressure = fill(0.35, first(PLANE))
    pressure[1, 3] = 0.1
    laws = (; pressure, electron_thermal_bath = (affine(4.16, -266.24), nothing))
    gates = (field_rtol = 1e-2, pressure_rtol = 0.1)
    for (message, options) in (
        on_rank(1, "pressure must be finite and positive") => (;),
        ["rejected level 0 (trial_limit)", "pressure_positivity"] => (; max_levels = 0, gates...),
    )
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
    # rounded sums cannot tell the momentum, and the exact ones give zero.
    ions = bounded_plasma(PLANE)
    for ps in ions, a in (ps.x..., ps.weight)
        a[2:2:end] .= a[1:2:end]
    end
    for ps in ions, v in ps.v
        v[2:2:end] .= .-v[1:2:end]
    end
    st, _ = whole(PLANE, COLD; ions)
    fields = mixed_hall_pic_state(divided(PLANE, COLD; ions)).fields
    @test all(u -> all(iszero, parent(u)), fields.ui)
    @test largest_error(st.fields.n, fields.n) == 0
end
