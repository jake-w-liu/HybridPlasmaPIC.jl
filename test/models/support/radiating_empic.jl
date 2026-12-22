# Relativistic particles that lose momentum by radiation while they drive the electromagnetic
# field. The files that test their model include this fixture.
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
grid() = FourierGrid((4,), (4.0,))

function particles(v; q, m = 1)
    ps = ParticleSet{1,Float64}(4; q, m)
    ps.x[1] .= 0.5:3.5
    foreach((out, a) -> out .= a, ps.v, v)
    ps.weight .= 1 / 4
    return ps
end

# Uniform electrons move in the plane across a uniform B, and fixed ions balance their charge.
const C, B, DRAG, DENSITY = 2.0, 1.5, 1 / 8, 1 / 4
const START, SEED = 0.9 - 0.6im, 0.25 + 0.125im
function beam(options = (;); drag = DRAG, variable_dt = true, receiver = nothing)
    species = [particles((reim(START)..., 0); q = -1), particles((0, 0, 0); q = 1)]
    mobile, relativistic = [true, false], true
    inner = EMPIC(grid(), species; c = C, mobile, relativistic, options...)
    foreach(fill!, (inner.E[1], inner.E[2], inner.B[3]), (reim(SEED)..., B))
    source = (; dt = 1 / 4, radiation_coefficients = (drag, 0), radiation_receiver = receiver)
    return init!(RadiatingEMPICStepper(inner, species; variable_dt, source...), species), species
end

# The steps 1/4, 1/8 and 1/8 have two field intervals each. Every kick has a time and an
# interval. From the second step on, the electrons with strides take every field interval.
const SCHEDULES = (
    common = (;),
    strides = (; species_stride = [2, 0]),
    calendar = (; species_dt = [3 / 16, 0], event_budget = 16),
)

const TOLERANCE = (x = 1 / 2, v = 1 / 2, E = 1 / 2, B = 1 / 2, clock = 1e-13)
const CONTROL = (
    pair = :projected_euler_heun_v1,
    metric = :component_max_v1,
    domain = :cic_tsc_continuous_v1,
    atol = TOLERANCE,
    rtol = map(zero, TOLERANCE),
    h_min = 1 / 128,
    h_max = 1 / 4,
    max_trials = 64,
    max_force_evals = 1000,
    max_deposits = 10_000,
    max_fft_calls = 10_000,
    max_report_cells = 1_000_000,
)
const FULL_TIME = (; species_dt = [1 / 4, 0], event_budget = 16, error_control = CONTROL)

# Electrons and ions in a wave of B. They lose energy into a receiver of finite capacity.
function received(options = (;); capacity = 1 / 256)
    electrons = particles((0.5, [0.25, -0.25, 0.25, -0.25], 0); q = -1)
    species = [electrons, particles((0, 0.5, 0.25); q = 1)]
    inner = EMPIC(grid(), species; relativistic = true, c = 1, options...)
    inner.B[3] .= [1.25, 1.0, 0.75, 1.0]
    radiation_receiver = (; capacity, fraction = 3 / 4, cooling_power = 1 / 64)
    source = (; dt = 1 / 16, radiation_coefficients = (1 / 8, 1 / 4), radiation_receiver)
    return init!(RadiatingEMPICStepper(inner, species; source...), species), species
end
