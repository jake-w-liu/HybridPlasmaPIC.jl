# Time and memory of a step of IonizingElectrostaticPIC with each of its reactions.
#
#   julia --startup-file=no --threads=1 --project=. benchmark/ionizing_electrostatic.jl
#
# Each model starts with 65,536 warm electrons and as many ions in 1024 cells. About one electron in
# a hundred reacts with the prescribed gases in a step. Each row gives the median time and the least
# allocation of five steps after a first one, and the pairs that the last step created and removed.
#
# Names of models as arguments measure only these. The arguments `profile NAME` show instead where
# the steps of one of the models spend their time.
# Times are observations without a gate.
using HybridPlasmaPIC, Printf, Profile, Random

const CELLS, COUNT, STEP, SAMPLES = 1024, 65_536, 1 / 256, 5
const MASSES = (1, 2)

function particles(; unequal = false)
    rng = Xoshiro(1)
    places = rand(rng, COUNT)
    return map([(-1, MASSES[1], 0), (1, MASSES[2], COUNT)]) do (q, m, offset)
        ps = ParticleSet{1,Float64}(COUNT; q, m)
        ps.x[1] .= places
        foreach(v -> randn!(rng, v), ps.v)
        ps.weight .= 1 / COUNT
        ps.id .= offset .+ (1:COUNT)
        if unequal && q < 0
            # Every other electron has three times the weight.
            ps.weight[1:2:end] ./= 2
            ps.weight[2:2:end] .*= 3 / 2
        end
        ps
    end
end

# The sources need fresh generators of random numbers for each model.
function sources()
    drift, warmth, stock = (0.2, 0.0, 0.0), 1 / 4, 4
    ionization = (cross_section = 1, E_iz = 1 / 8)
    gas = (; ionization..., neutral_inventory = stock, neutral_velocity = drift)
    none = (neutral_inventory = 0, cross_section = 0, E_iz = 1 / 8)
    table = (energy = (1 / 8, 1, 4), cross_section = (0, 2, 1), above_table = :hold)
    streams = ((fraction = 3 / 4, velocity = drift), (fraction = 1 / 4, velocity = (0.0, 1.0, 0.0)))
    heat(inventory) = 3 / 2 * sum(MASSES) * inventory * warmth^2
    each(value) = fill(value, CELLS)
    cold = each((inventory = stock / CELLS, velocity = drift))
    warm = each((; first(cold)..., thermal_energy = heat(stock / CELLS)))
    elastic = (mass = 4, velocity = drift, rng = Xoshiro(3))
    # The model accepts these options only in this order.
    equal = (rate = 5 / 2, weight = 1 / COUNT, rng = Xoshiro(4))
    unequal = (rate = 5 / 2, policy = :unequal_weight, rng = Xoshiro(4))
    atoms = (; unequal..., neutral_transport = :ballistic)
    reusing = (; ionization..., neutral_inventory = 0, recombination = atoms)
    return (;
        none,
        gas,
        table = (; gas..., cross_section = table),
        streams = (; ionization..., neutral_inventory = stock, neutral_streams = streams),
        finite_mass = (;
            gas...,
            impact_recoil = (neutral_mass = sum(MASSES), electron_fraction = 1 / 4),
        ),
        warm_gas = (; gas..., neutral_thermal_energy = heat(stock)),
        cells = (; ionization..., neutral_cells = cold),
        moving_cells = (;
            ionization...,
            neutral_cells = cold,
            neutral_cell_transport = :ballistic_periodic,
            neutral_cell_supply = each(1 / CELLS),
            neutral_cell_exhaust = each(1 / 4),
        ),
        warm_cells = (; ionization..., neutral_cell_baths = warm),
        moving_warm_cells = (;
            ionization...,
            neutral_cell_baths = warm,
            neutral_cell_bath_transport = :ballistic_moments,
        ),
        elastic = (; none..., elastic_neutral = (; elastic..., nσ = 1)),
        elastic_gas = (;
            none...,
            elastic_neutral = (;
                elastic...,
                inventory = stock,
                cross_section = 1 / 4,
                thermal_energy = 3 / 2 * elastic.mass * stock * warmth^2,
            ),
        ),
        equal_pairs = (; none..., recombination = equal),
        unequal_pairs = (; none..., recombination = unequal),
        atoms = (; none..., recombination = atoms),
        mixed_atoms = (; reusing..., reuse_products = true),
        atoms_in_cells = (; reusing..., reuse_products = :cell_local),
        atoms_on_paths = (;
            reusing...,
            reuse_products = :ballistic_residence,
            residence_budget = 10^8,
        ),
    )
end

function model(name)
    options = getproperty(sources(), name)
    # An atom cannot react with a heavier electron, so the models that use their atoms again have
    # the same weight everywhere, as have the pairs of equal weight.
    species = particles(; unequal = name in (:unequal_pairs, :atoms))
    grid = FourierGrid((CELLS,), (1.0,))
    st = IonizingElectrostaticPIC(grid, species; rng = Xoshiro(2), options...)
    init!(st, species)
    step!(st, species, STEP)
    return st, species
end

function measure(name)
    st, species = model(name)
    before = 0
    samples = map(1:SAMPLES) do _
        before = nparticles(species[1])
        @timed step!(st, species, STEP)
    end
    seconds = sort!([sample.time for sample in samples])[(end+1)÷2]
    megabytes = minimum(sample.bytes for sample in samples) / 1e6
    created = electrostatic_diagnostics(st, species).last_ionization.events
    removed = before + created - nparticles(species[1])
    row = (string(name), 1e3 * seconds, megabytes, created, removed)
    println(Printf.format(Printf.format"%-18s %9.1f ms %9.2f MB %6d created %6d removed", row...))
    return nothing
end

function profile(name; steps = name in (:mixed_atoms, :atoms_on_paths) ? 1 : 10)
    st, species = model(name)
    Profile.init(; n = 10^7, delay = 0.001)
    Profile.@profile foreach(_ -> step!(st, species, STEP), 1:steps)
    Profile.print(; format = :flat, sortedby = :count, mincount = 50, noisefloor = 2)
    return nothing
end

const NAMES = keys(sources())
known(name) = Symbol(name) in NAMES
if length(ARGS) == 2 && ARGS[1] == "profile" && known(ARGS[2])
    profile(Symbol(ARGS[2]))
elseif all(known, ARGS)
    foreach(measure, isempty(ARGS) ? NAMES : Symbol.(ARGS))
else
    error("Usage: ionizing_electrostatic.jl [NAME...] or profile NAME, with the names $NAMES")
end
