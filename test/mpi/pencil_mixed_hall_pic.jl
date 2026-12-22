# Kinetic ions with fluid electrons between two walls on 4 ranks. Each law has a test with the
# serial model. Here both models make the same steps and must give the same receipts.
using HybridPlasmaPIC, Test, Main.TestSupport
include("../support/pencil_fields.jl")
include("../support/pencil_particles.jl")
include("../support/pencil_mixed_hall.jl")
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const SPITZER =
    (parallel = 0.1, perpendicular = 0.02, reference_temperature = 0.3, magnetic_scale = 0.5)
const FINITE = (coefficient = 0.1, temperature = 0.4, heat_capacity = 0.5)
const COOLING = (initial = 0.5, asymptote = 0.1, timescale = 0.25)
const PENALTY = (targets = ((0.5, 0.7), (0.6, 0.8)), sat_speeds = (0.5, 0.25))
const CONTROL = (max_levels = 3, field_rtol = 1e-4)
wave(k) = [1 + cos(k * i + j) / 4 for i = 1:7, j = 1:6]

# The laws for the ions at the walls, for the electrons and for their heat.
const CASES = (
    isothermal = (PLANE, IsothermalElectrons(0.3), (; shape = CIC(), PENALTY...)),
    fluxes = (
        BOX,
        EvolvingElectrons(5 / 3),
        (
            shape = TSC(),
            ion_boundary = (:specular, :absorbing),
            electron_conductivity = 0.05,
            electron_outward_heat_flux = (0.01, -0.02),
        ),
    ),
    baths = (
        BOX,
        EvolvingElectrons(3 / 2),
        (
            shape = PCS(),
            ion_boundary = (0.3, :specular),
            electron_conductivity = (0.05, 0.02, 0.03),
            electron_thermal_bath = (
                (coefficient = 0.1, temperature = 0.5),
                (coefficient = 0.05, temperature = COOLING),
            ),
            electron_temperature_relaxation = (rate = 0.5, temperature = 0.4),
            PENALTY...,
        ),
    ),
    sheath = (
        PLANE,
        EvolvingElectrons(3 / 2),
        (
            shape = TSC(),
            ion_boundary = (:absorbing, 0.5),
            ion_sheath_potential = (0.6, -0.05),
            electron_conductivity = SPITZER,
            electron_thermal_bath = ((; outward_flux = (intercept = 0.01, slope = -0.5)), FINITE),
            electron_temperature_relaxation = (rate = wave(1), temperature = wave(2)),
        ),
    ),
    saturated = (
        BOX,
        EvolvingElectrons(5 / 3),
        (
            shape = CIC(),
            electron_conductivity = (; SPITZER..., electron_mass = 0.1, alpha = 0.5),
            electron_thermal_bath = (FINITE, nothing),
        ),
    ),
)

# The energy of the magnetic field and that of the electrons. The nodes at both walls have half
# of a cell each.
function energies(st)
    volumes, closure = st.op.sbp.H .* prod(Base.tail(st.op.dx)), st.model.closure
    evolving = closure isa EvolvingElectrons
    electrons = evolving ? sum(volumes .* st.fields.pe) / (closure.γ - 1) : 0
    return sum(b -> sum(volumes .* b .^ 2), st.fields.B) / 2, electrons
end
totals(st, species) = (H._open_hall_particle_totals(species), energies(st)...)

# The receipts of the last step, as pairs of those from both models.
function receipts(st, sim, (ions, field, electrons), species)
    r, state = st.last_report, mixed_hall_pic_state(sim)
    report, magnetic, control = state.report, state.report.field, state.report.field.controller
    after, last_field, last_electrons = totals(st, species)
    kick(r) = (r.kick_energy, r.kick_work, r.kick_momentum)
    lost = ions.kinetic + r.kick_energy - after.kinetic
    rows = (
        clock = (r.step, r.time, r.dt) => (state.step, state.time, magnetic.dt),
        control = (r.level, r.segments, r.error, r.tolerance) =>
            (control.level, control.segments, control.error, control.tolerance),
        field = (r.field, field, last_field) =>
            (magnetic.field, magnetic.magnetic_energy_before, magnetic.magnetic_energy_after),
        kick = (kick(r), r.kick_energy - r.kick_work) => (kick(report), report.kick_defect),
        exits = Tuple(st.last_exits) => Tuple(report.exits),
        ions = (ions, after, after) => (report.ion_before, report.ion_after, state.totals),
        energy = (after.kinetic - ions.kinetic, lost) =>
            (report.ion_energy_change, report.ion_energy_lost),
    )
    wall, heat = st.ion_wall_history, st.thermal
    wall === nothing || (rows = (; rows..., wall = Tuple(wall.last) => Tuple(report.ion_wall)))
    heat === nothing && return rows
    mine, history = magnetic.thermal, heat.history[]
    rows = (;
        rows...,
        electrons = (history.last, electrons, last_electrons) =>
            (mine.ledger, mine.energy_before, mine.energy_after),
        pressure = (history.error, history.tolerance) =>
            (control.pressure_error, control.pressure_tolerance),
        conduction = (heat.conduction.history[].last,) => (mine.conduction,),
    )
    if heat.thermostat !== nothing
        given = heat.thermostat.history[]
        thermostat = (mine.thermostat, state.thermostat_cumulative)
        rows = (; rows..., thermostat = (given.last, given.cumulative) => thermostat)
    end
    bath, given = mine.boundary_heat, heat.bath.history[]
    net = given.last.outward .- given.last.inward
    rows = (;
        rows...,
        bath = (net, given.last.represented_inward) =>
            (bath.ideal_outward, bath.represented_inward),
    )
    if haskey(bath, :ideal_inward)
        directions = (
            bath.ideal_inward,
            bath.ideal_removed,
            bath.represented_inward,
            bath.ideal_joint_entropy,
            bath.represented_joint_entropy,
        )
        rows = (; rows..., directions = parts(given.last) => directions)
    end
    phase = state.heat_phase
    phase === nothing && return rows
    return (; rows..., phase = (r.time, given.cumulative) => (phase.elapsed, phase.cumulative))
end
parts(x) = ntuple(i -> getfield(x, i), nfields(x))

"Return the largest difference between the numbers of two receipts."
function gap((a, b))
    expected, actual = contents(a...), contents(b...)
    first.(expected) == first.(actual) || return Inf
    return maximum(map((x, y) -> Float64(abs(last(x) - last(y))), expected, actual))
end

@testset "Both models make the same steps: $name" for name in keys(CASES)
    grid, closure, options = CASES[name]
    pressure = closure isa EvolvingElectrons ? (; pressure_rtol = 1e-3) : (;)
    options = (; CONTROL..., pressure..., options...)
    st, species = whole(grid, closure; options...)
    sim = divided(grid, closure; options...)
    start = mixed_hall_pic_state(sim)
    @test (start.time, start.step, start.report) == (0, 0, nothing)
    @test all(<=(1e-13), errors(sim, st, species))
    for dt in (1 / 32, 1 / 64)
        before = totals(st, species)
        step!(st, species, dt)
        @test step!(sim, dt) === sim
        RANK == 0 && println(stderr, "TRIAL ", name, " ", errors(sim, st, species))
        @test all(<=(1e-13), errors(sim, st, species))
        gaps = map(gap, receipts(st, sim, before, species))
        RANK == 0 && println(stderr, "TRIAL ", st.last_report.level, " ", gaps)
        @test all(<=(1e-12), gaps)
    end
end
