# Time and memory of a step of IonizingElectrostaticPIC with each of its reactions.
#
#   julia --startup-file=no --threads=1 --project=. benchmark/ionizing_electrostatic.jl
#
# Each model starts with 65,536 warm electrons and as many ions in 1024 cells. About one electron in
# a hundred reacts with the prescribed gases in a step. Each row gives the median time and the least
# allocation of five steps after a first one, and the pairs that the last step created and removed.
# Log each sample and the warm costs of setup, diagnostics and a raw checkpoint separately. The
# peak resident size includes compilation and earlier models in the same process.
#
# Names of models as arguments measure only these. The arguments `profile NAME` show instead where
# the steps of one of the models spend their time. Each revision runs in its own process. Both
# restart formats must restore the state and repeat the next step in a fresh process. Checkouts
# in baseline, baseline2, ... use the same packages through shared_environment.jl. Compare every
# saved value and diagnostic with the current revision for models with the same physics.
# Times have no gate.
using HybridPlasmaPIC, FFTW, Printf, Profile, Random, Serialization

Threads.nthreads() == 1 || error("Run with JULIA_NUM_THREADS=1")
FFTW.set_num_threads(1)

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

function build(name)
    options = getproperty(sources(), name)
    # An atom cannot react with a heavier electron, so the models that use their atoms again have
    # the same weight everywhere, as have the pairs of equal weight.
    species = particles(; unequal = name in (:unequal_pairs, :atoms))
    grid = FourierGrid((CELLS,), (1.0,))
    st = IonizingElectrostaticPIC(grid, species; rng = Xoshiro(2), options...)
    init!(st, species)
    return st, species
end

cost(sample) = (ms = 1e3 * sample.time, bytes = sample.bytes)

function measure(name, directory)
    build(name)
    setup = @timed build(name)
    st, species = setup.value
    step!(st, species, STEP)
    before = 0
    samples = map(1:SAMPLES) do _
        before = nparticles(species[1])
        @timed step!(st, species, STEP)
    end
    seconds = sort!([sample.time for sample in samples])[(end+1)÷2]
    megabytes = minimum(sample.bytes for sample in samples) / 1e6
    electrostatic_diagnostics(st, species)
    report = @timed electrostatic_diagnostics(st, species)
    created = report.value.last_ionization.events
    removed = before + created - nparticles(species[1])
    row = (string(name), 1e3 * seconds, megabytes, created, removed)
    println(Printf.format(Printf.format"%-18s %9.1f ms %9.2f MB %6d created %6d removed", row...))
    println((; name, setup = cost(setup), steps = cost.(samples), diagnostics = cost(report)))
    flush(stdout)
    path = joinpath(directory, string(name))
    save_checkpoint(path, st, species)
    saved = @timed save_checkpoint(path, st, species)
    load_checkpoint!(build(name)..., path)
    fresh = build(name)
    loaded = @timed load_checkpoint!(fresh..., path)
    file_bytes, peak_bytes = filesize(path), Sys.maxrss()
    println((; name, save = cost(saved), load = cost(loaded), file_bytes, peak_bytes))
    flush(stdout)
    serialize(path * ".diagnostics", report.value)
    archive_run(path * ".archive", st, species; rng_seed = 2)
    step!(st, species, STEP)
    save_checkpoint(path * ".next", st, species)
    return nothing
end

# Compare numbers including signed zeros, rather than object identity or the sharing of BigInts
# in a serialized record. The two revisions must use the same schema.
Base.@nospecializeinfer function same(@nospecialize(a), @nospecialize(b))
    typeof(a) === typeof(b) || return false
    if a isa AbstractArray
        axes(a) == axes(b) || return false
        eltype(a) <: Number && return isequal(a, b)
        return all(i -> same(a[i], b[i]), eachindex(a))
    elseif a isa Union{Number,AbstractString,Symbol,Type} || nfields(a) == 0
        return isequal(a, b)
    end
    return all(i -> same(getfield(a, i), getfield(b, i)), 1:nfields(a))
end

function replay(name, directory)
    path = joinpath(directory, string(name))
    saved, after = deserialize(path), deserialize(path * ".next")
    report = deserialize(path * ".diagnostics")
    for (restore!, file) in ((load_checkpoint!, path), (load_archive!, path * ".archive"))
        st, species = build(name)
        restore!(st, species, file)
        state() = HybridPlasmaPIC._checkpoint_state(st, species)
        same(saved, state()) || error("$(restore!) changed the saved state of $name")
        same(report, electrostatic_diagnostics(st, species)) ||
            error("$(restore!) changed the diagnostics of $name")
        step!(st, species, STEP)
        same(after, state()) || error("$(restore!) changed the next step of $name")
    end
    println(name, " repeated the next step from the checkpoint and the archive")
    return nothing
end

function profile(name; steps = name in (:mixed_atoms, :atoms_on_paths) ? 1 : 10)
    st, species = build(name)
    step!(st, species, STEP)
    Profile.init(; n = 10^7, delay = 0.001)
    Profile.@profile foreach(_ -> step!(st, species, STEP), 1:steps)
    Profile.print(; format = :flat, sortedby = :count, mincount = 50, noisefloor = 2)
    return nothing
end

function compare(names)
    root = realpath(joinpath(@__DIR__, ".."))
    baselines = filter(file -> occursin(r"^baseline\d*$", file), readdir(root))
    mktempdir() do directory
        for folder in ["."; baselines]
            project = joinpath(root, folder)
            output = folder == "." ? directory : mkdir(joinpath(directory, folder))
            revision = readchomp(`git -C $project rev-parse HEAD`)
            println((; revision, julia = VERSION, cpu = Sys.CPU_NAME, cells = CELLS, count = COUNT))
            flush(stdout)
            script = `$(Base.julia_cmd()) --startup-file=no --project=$project $(@__FILE__)`
            run(`$script measure $output $names`)
            run(`$script replay $output $names`)
            folder == "." && continue
            for name in names, suffix in ("", ".next", ".diagnostics")
                file = name * suffix
                old = deserialize(joinpath(output, file))
                new = deserialize(joinpath(directory, file))
                same(old, new) || error("Different states for $file at $revision")
            end
            println("All saved values agree with ", revision)
        end
    end
end

const NAMES = keys(sources())
known(name) = Symbol(name) in NAMES
if length(ARGS) == 2 && ARGS[1] == "profile" && known(ARGS[2])
    profile(Symbol(ARGS[2]))
elseif length(ARGS) >= 3 && ARGS[1] in ("measure", "replay") && all(known, ARGS[3:end])
    operation = ARGS[1] == "measure" ? measure : replay
    foreach(name -> operation(Symbol(name), ARGS[2]), ARGS[3:end])
elseif all(known, ARGS)
    compare(isempty(ARGS) ? collect(string.(NAMES)) : ARGS)
else
    error("Usage: ionizing_electrostatic.jl [NAME...] or profile NAME, with the names $NAMES")
end
