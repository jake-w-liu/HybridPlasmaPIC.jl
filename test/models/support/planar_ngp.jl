# Particles on a few cells of unit size that give their whole charge to the nearest node. The
# files that test their models include this fixture.
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
grid(n = 4, T = Float64; cell = 1) = FourierGrid((n,), (T(cell * n),))
largest(f) = maximum(abs, f)

function particles(x, u; w = zero(u), weight = 1, q = 1, m = 1, T = Float64)
    ps = ParticleSet{1,T}(length(x); q, m)
    foreach(copyto!, (ps.x[1], ps.v[1], ps.v[2]), (x, u, w))
    ps.weight .= weight
    return ps
end
# Two charges leave a node in opposite directions, and a fixed charge balances them there.
charged_pair() = [particles([0, 0], [1, -1]), particles([0], [0]; q = -2)]
# Coincident streams of opposite charge feel no field, so all their motion is rational.
streams() = [particles([1 / 2, 7 / 2], [1, -1]; q) for q in (1, -1)]

# On three or four cells of unit size, a central difference divided by 2*sin(2pi/n) is the
# derivative of every mode, except for the mean and the alternating part, which it cannot see.
# It also inverts itself, so this is the field of a density.
function field(density)
    n = length(density)
    return (circshift(density, 1) .- circshift(density, -1)) ./ (4pi / n * sin(2pi / n))
end

# An interval is accepted if its two stages agree within `tol`.
control(tol = 1 / 2; h_min = 1 / 128, h_max = 1 / 2, trials = 128) = (
    pair = :projected_euler_heun_v1,
    metric = :component_max_v1,
    domain = :ngp_planar_one_sided_v1,
    atol = (x = tol, v = tol, E = tol, B = tol, clock = 128eps()),
    rtol = (x = 0.0, v = 0.0, E = 0.0, B = 0.0, clock = 0.0),
    h_min = h_min,
    h_max = h_max,
    max_trials = trials,
    max_force_evals = 100_000,
    max_deposits = 1_000_000,
    max_fft_calls = 100_000,
    max_report_cells = 2_000_000,
)
stepper(species; cells = grid(), error_control = control(), options...) =
    PlanarNGPEMPICStepper(cells, species; error_control, options...)
calendar(; options...) =
    stepper(streams(); species_dt = [1 / 2, 3 / 4], event_budget = 64, options...)

# Replace one entry of nested named tuples.
damage(value, name, rest...) = state -> merge(
    state,
    (; name => isempty(rest) ? value : damage(value, rest...)(state[name])),
)
