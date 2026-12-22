# A plasma of kinetic ions and fluid electrons, divided between ranks. The tests of the hybrid
# models include this file after `pencil_particles.jl`.

"""
    plasma()

Return one proton near the center of each cell, so that no node is empty, and nine alpha
particles anywhere. They are the same on every rank.
"""
function plasma()
    protons, alphas = population(prod(N); q = 1, m = 1), population(9; q = 2, m = 4)
    rng = Xoshiro(1)
    load_lattice!(protons, (0.0, 0.0, 0.0), LENGTHS, N)
    foreach((x, dx) -> x .+= dx / 4 .* (2 .* rand(rng, length(x)) .- 1), protons.x, CELLS.dx)
    protons.weight .= prod(CELLS.dx) .* (protons.weight .+ 1) ./ 2
    return [protons, alphas]
end

# A uniform field and two positive pressures, each with small random parts of all waves.
const GUIDE = (0.6, -0.5, 0.7)
const FIELD = [guide .+ (rand(Xoshiro(c), N...) .- 1 / 2) ./ 5 for (c, guide) in enumerate(GUIDE)]
const PRESSURE = [(rand(Xoshiro(c), N...) .+ 2) ./ 8 for c = 4:5]

# The electric field of an antenna.
const WAVE = (mode = (1, -1, 1), cosine = (0.1, 0.2, -0.1), sine = (-0.2, 0.1, 0.3))

"Return the pressures that a model stores: one, or those across and along the field."
pressures(model, closure) =
    closure isa EvolvingCGLElectrons ? Tuple(gyrotropic_electron_pressures(model)) :
    (model.fields.pe,)

"""
    divided(species, closure; options...)

Return a distributed model that holds the fields `FIELD` and `PRESSURE`. The entries of
`antenna` replace those of `WAVE` or add others, `heat` holds the conductivities along the axes
or a tensor, and further options go to the `HybridModel`.
"""
function divided(
    species,
    closure;
    grid = pencils(),
    shape = CIC(),
    antenna = nothing,
    heat = (;),
    physics...,
)
    source = antenna === nothing ? nothing : merge(WAVE, antenna)
    model = HybridModel(closure; physics...)
    hybrid = distributed_hybrid(grid, species, model; shape, antenna = source, heat...)
    foreach(fill_cells!, FIELD, hybrid.fields.B)
    foreach(fill_cells!, PRESSURE, pressures(hybrid, closure))
    return hybrid
end
