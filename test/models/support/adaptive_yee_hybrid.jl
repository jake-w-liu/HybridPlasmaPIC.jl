# Small plasmas for the tests of the adaptive Yee hybrid model.
using HybridPlasmaPIC, LinearAlgebra, Test, Main.TestSupport
include("../../support/adaptive_yee.jl")

const SIDES = BOX ./ 2
const DENSITY, STEP = 4, 1 / 64
const PATH = AdaptiveYeePathIonDensity(DENSITY)
# The same density with ions of two species, whose charge numbers are 1 and 2.
named(ion_species; background = DENSITY, options...) =
    AdaptiveYeePathIonDensity(background; ion_species, charge_numbers = [1, 2], options...)
diagnose = adaptive_yee_hybrid_state

ion(x, v; q = 4.0) = (position = x, velocity = v, charge = q, mass = 4.0)
kinetic(ions) = sum(p -> Q(p.mass) * sum(abs2, Q.(p.velocity)) / 2, ions)
# One ion in each cell, at the same place of all cells.
function lattice(velocity)
    cells = vec(collect(Iterators.product(0:1, 0:1, 0:1)))
    return [ion((cell .+ (0.25, 0.375, 0.6875)) .* SIDES, velocity(cell[1])) for cell in cells]
end

# Two layers of ions that pass each other in a sheared field.
shear(x) = (1.0, x[1] < 1 ? 0.25 : -0.25, 0.0)
const STREAMS = lattice(i -> (0.0, iseven(i) ? 0.25 : -0.25, 0.0))

# Ions that leave a uniform field alone: one at rest, and a neutral one that moves.
const RESTING = [
    ion((0.3125, 0.4375, 0.65625), (0.0, 0.0, 0.0)),
    ion((0.9375, 0.5, 0.75), (0.5, 0.25, -1.0); q = 0.0),
]
const UNIFORM = Returns((0.5, 0.25, 1.0))

function yee(field, ions, density = DENSITY; mesh = yee_mesh(), dt = STEP, atol = 1e-8, options...)
    magnetic = flux(AdaptiveYeeTopology(mesh), field)
    limits = (edge_atol = atol, face_atol = atol, position_atol = 1e-12, velocity_atol = 1e-12)
    counts = (max_iterations = 40, max_orbit_iterations = 40)
    return AdaptiveYeeHybridPIC(mesh, magnetic, ions, density; dt, limits..., counts..., options...)
end
at_rest(density = DENSITY; options...) = yee(UNIFORM, RESTING, density; options...)
advanced(model, steps = 1) = (foreach(_ -> step!(model), 1:steps); model)
leaves(model) = model._state[].coupling.mesh
# The cell of the unrefined mesh that contains a leaf.
base((level, cell)) = map(i -> ((i - 1) >> level) + 1, cell)
heat_density(model) = diagnose(model).electron_heat.energy ./ leaves(model).volumes
