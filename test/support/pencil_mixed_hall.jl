# Kinetic ions and fluid electrons between two walls, divided between ranks. The tests of the
# distributed open Hall model include this file after `pencil_particles.jl`.
const H = HybridPlasmaPIC

# A grid is its number of nodes and its lengths. Four ranks divide the second axis of the plane,
# and the second and third axis of the box. No two sides of a cell are equal.
const PLANE = ((7, 6), (3.0, 4.2))
const BOX = ((5, 5, 4), (2.4, 3.5, 2.0))

"""
    bounded_plasma(grid)

Return protons and alpha particles, which are the same on every rank. They fill the grid evenly.
Two ions of each kind are about to reach the walls.
"""
function bounded_plasma((n, lengths))
    D, counts = length(n), (2 * n[1], Base.tail(n)...)
    return map([(1, 1, 0), (2, 4, 7)]) do (q, m, namespace)
        rng, ps = Xoshiro(m), ParticleSet{D,Float64}(prod(counts); q, m)
        noise() = 2 .* rand(rng, length(ps.weight)) .- 1
        load_lattice!(ps, zero.(lengths), lengths, counts)
        foreach((x, side, count) -> x .+= side / count / 4 .* noise(), ps.x, lengths, counts)
        foreach(v -> v .= noise() ./ 2, ps.v)
        ps.x[1][[1, end]] .= (1e-3, lengths[1] - 1e-3)
        ps.v[1][[1, end]] .= (-1, 1)
        ps.weight .= prod(lengths ./ counts) .* (3 .+ noise()) ./ 4m
        ps.tag .= rand(rng, UInt32(0):UInt32(9), length(ps.tag))
        return assign_global_particle_ids!(ps; species = namespace)
    end
end

# A random magnetic field, a random pressure and that of the electrons outside.
seed_field(n) = ntuple(c -> (0, 0.5, 0.7)[c] .+ rand(Xoshiro(c), n...) ./ 5, 3)
seed_pressure(n) = (rand(Xoshiro(4), n...) .+ 2) ./ 8
const INFLOW = (; electron_inflow_pressure = (0.3, 0.2))
const FLOOR = 0.05 # No node has a smaller density.

"Only rank 1 holds a bad value. Its own error tells what is wrong, and no rank goes on."
at_fault(message, operation) = on_rank(1, message) => operation

"Return the part of each global array that this rank owns."
owned(arrays, op) = map(a -> fill_cells!(a, distributed_field(op)), arrays)

"""
    whole(grid, closure; ions, pressure, options...)

Return the serial model and its ions. The seed of its magnetic field must obey the constraints.
"""
function whole(
    grid,
    closure;
    ions = bounded_plasma(grid),
    pressure = seed_pressure(first(grid)),
    electron_outward_heat_flux = nothing,
    options...,
)
    n, op, species = first(grid), MixedShockOperators(grid...), ions
    B = map(similar, seed_field(n))
    project_mixed_field!(B, seed_field(n), op, MixedHallProjectionWorkspace(op))
    electrons = closure isa EvolvingElectrons ? (pe = pressure, INFLOW...) : (;)
    if electron_outward_heat_flux !== nothing
        electron_thermal_bath = map(q -> (; outward_flux = q), electron_outward_heat_flux)
        electrons = (; electrons..., electron_thermal_bath)
    end
    closed = OpenHallReservoir(1.0, -1.0, 0.0)
    limits = (rng = Xoshiro(1), max_births = 0, max_particles = 1000, max_draws = 0)
    st = OpenHallHybrid(
        op,
        HybridModel(closure; nfloor = FLOOR),
        species,
        [(closed, closed) for _ in species];
        B,
        namespaces = [0, 7],
        limits...,
        electrons...,
        options...,
    )
    return init!(st, species), species
end

"""
    divided(grid, closure; ions, pressure, nfloor, comm, options...)

Return the distributed model for the same plasma, which projects the seed of the field itself.
With `comm = MPI.COMM_SELF` each rank has a complete model of its own.
"""
function divided(
    grid,
    closure;
    ions = bounded_plasma(grid),
    pressure = seed_pressure(first(grid)),
    nfloor = FLOOR,
    comm = MPI.COMM_WORLD,
    options...,
)
    op = distributed_mixed_shock_operators(grid...; comm)
    evolving = closure isa EvolvingElectrons
    electrons = evolving ? (pressure = only(owned((pressure,), op)), INFLOW...) : (;)
    return distributed_mixed_hall_pic(
        op,
        HybridModel(closure; nfloor),
        comm === MPI.COMM_SELF ? ions : share(ions),
        owned(seed_field(first(grid)), op);
        electrons...,
        options...,
    )
end

"Return the largest difference between the numbers in two receipts, or `Inf` for unlike ones."
function gap((a, b))
    expected, actual = contents(a...), contents(b...)
    first.(expected) == first.(actual) || return Inf
    distance(x::Number, y::Number) = Float64(abs(x - y))
    distance(x, y) = isequal(x, y) ? 0.0 : Inf
    return maximum(map((x, y) -> distance(last(x), last(y)), expected, actual))
end

"Return the largest differences from the serial model as parts of the largest values."
function errors(sim, st, species)
    state, given = mixed_hall_pic_state(sim), st.fields
    vectors = map(name -> field_error(getfield(given, name), state.fields[name]), (:B, :E, :J, :ui))
    density = field_error((given.n,), (state.fields.n,))
    pressure = field_error((given.pe,), (state.fields.pe,))
    return (vectors..., density, pressure, particle_error(state.species, species))
end
