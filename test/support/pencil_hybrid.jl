# A plasma of kinetic ions and fluid electrons, divided between ranks. The tests of the hybrid
# models include this file after `pencil_particles.jl`.

"""
    ions(; per_cell = 1, alphas = 9)

Return `per_cell` protons for each cell, which are spread so evenly that no node is empty, and
alpha particles anywhere. They are the same on every rank.
"""
function ions(; per_cell = 1, alphas = 9)
    counts, rng = (per_cell * N[1], N[2:3]...), Xoshiro(1)
    protons, heavy = population(prod(counts); q = 1, m = 1), population(alphas; q = 2, m = 4)
    load_lattice!(protons, (0.0, 0.0, 0.0), LENGTHS, counts)
    distances = LENGTHS ./ counts
    foreach((x, dx) -> x .+= dx / 4 .* (2 .* rand(rng, length(x)) .- 1), protons.x, distances)
    protons.weight .= prod(distances) .* (protons.weight .+ 1) ./ 2
    return [protons, heavy]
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

"Return the largest differences from a serial model as parts of the largest values."
function errors(model, hybrid, species)
    f, mine, closure = hybrid.fields, model.fields, hybrid.model.closure
    vectors = map(name -> field_error(getproperty(f, name), mine[name]), (:B, :E, :J, :ui))
    density = field_error((f.n,), (mine.n,))
    pressure = field_error(pressures(hybrid, closure), pressures(model, closure))
    return (vectors..., density, pressure, particle_error(model.owners, species))
end
