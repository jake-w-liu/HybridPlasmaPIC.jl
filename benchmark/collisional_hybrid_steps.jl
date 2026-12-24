# What collisions add to a step of the hybrid model.
#
#   JULIA_NUM_THREADS=1 julia --project=. benchmark/collisional_hybrid_steps.jl [profile MODE]
#
# Protons and alpha particles move with resistive electrons on 16 by 16 cells. One step is timed
# without collisions, with both splits and with the exchange of heat. The table also gives the
# start, the diagnostics and a checkpoint. With `profile` the script prints where the steps of one
# mode spend their time.
using HybridPlasmaPIC, FFTW, Printf, Profile, Random, Statistics

Threads.nthreads() == 1 || error("Run with JULIA_NUM_THREADS=1")
FFTW.set_num_threads(1)

const EXCHANGE = (; electron_ion = ElectronIonThermalExchange(; coulomb_log = :resistivity))
const TWO_SIDED = (; variable_intervals = true, split = :coulomb_field_coulomb)
const MODES = (
    plain = (CIC(), nothing),
    one_sided = (CIC(), (;)),
    two_sided = (CIC(), TWO_SIDED),
    nearest_heat = (NGP(), EXCHANGE),
    linear_heat = (CIC(), EXCHANGE),
    cubic_heat = (PCS(), EXCHANGE),
)
const DT = 0.01

function ions(g)
    rng = Xoshiro(1)
    return map([(1, 1, 64, 0.8), (2, 4, 32, 0.1)]) do (q, m, per_cell, density)
        ps = ParticleSet{2,Float64}(per_cell * prod(g.n); q, m)
        foreach((x, L) -> x .= L .* rand!(rng, x), ps.x, g.L)
        foreach(v -> v .= sqrt(0.3 / m) .* randn!(rng, v), ps.v)
        set_density_weight!(ps, density, g)
        return ps
    end
end

function build(mode)
    shape, options = MODES[mode]
    g = FourierGrid((16, 16), (16.0, 16.0))
    species = ions(g)
    inner = HybridStepper(g, HybridModel(TransportElectrons(5 / 3); η = 0.01), shape, 0)
    fill!(inner.fields.B[1], 1)
    fill!(inner.fields.pe, 0.5)
    options === nothing && return inner, species
    rng, coulomb_log = Xoshiro(2), 10
    units = (; epsilon0 = sqrt(10), weight_to_number = 1)
    st = CollisionalHybridStepper(inner, species; dt = DT, rng, coulomb_log, units..., options...)
    return st, species
end

milliseconds(f) = 1e3 * median(@elapsed(f()) for _ = 1:7)

function measure(mode)
    st, species = build(mode)
    init!(st, species)
    advance!() = step!(st, species, DT)
    foreach(_ -> advance!(), 1:3)
    bytes = @allocated advance!()
    step = milliseconds(advance!)
    markers = sum(nparticles, species)
    receipt = if haskey(something(MODES[mode][2], (;)), :electron_ion)
        electron_ion_exchange_diagnostics(st, species)
        milliseconds(() -> electron_ion_exchange_diagnostics(st, species))
    else
        NaN
    end
    save, load, size = mktempdir() do directory
        path = joinpath(directory, "state")
        store() = save_checkpoint(path, st, species)
        restore() = load_checkpoint!(st, species, path)
        store(), restore()
        milliseconds(store), milliseconds(restore), filesize(path)
    end
    start = milliseconds(() -> init!(st, species))
    @printf(
        "%-13s %9.2f %9.0f %11d %9.2f %9.2f %9.2f %9.2f %9.2f\n",
        mode,
        step,
        1e6 * step / markers,
        bytes,
        receipt,
        start,
        save,
        load,
        size / 1e6
    )
end

if isempty(ARGS)
    println("Times in milliseconds, for a marker in nanoseconds, allocation in bytes, file in MB")
    columns = ("step", "marker", "allocation", "receipt", "start", "save", "load", "file")
    println(rpad("mode", 13), map(lpad, columns, (10, 10, 12, 10, 10, 10, 10, 10))...)
    foreach(measure, keys(MODES))
elseif length(ARGS) == 2 && ARGS[1] == "profile" && haskey(MODES, Symbol(ARGS[2]))
    st, species = build(Symbol(ARGS[2]))
    init!(st, species)
    step!(st, species, DT)
    finish = time() + 20
    Profile.init(; n = 10^7, delay = 0.002)
    Profile.@profile while time() < finish
        step!(st, species, DT)
    end
    Profile.print(; format = :flat, sortedby = :count, mincount = 100, noisefloor = 2)
else
    error("Usage: collisional_hybrid_steps.jl [profile MODE]")
end
