# What collisions add to a step of the hybrid model.
#
#   JULIA_NUM_THREADS=1 julia --project=. benchmark/collisional_hybrid_steps.jl [ARGUMENTS]
#
# Protons and alpha particles move with resistive electrons on 16 by 16 cells. One step is timed
# without collisions, with both splits and with the exchange of heat. The table also gives the
# start, the diagnostics and a checkpoint.
#
# The arguments `profile MODE` show where the steps of one mode spend their time. The directory of
# another checkout compares the steps with those of that revision. Both must reach the same bits,
# receipts included. shared_environment.jl gives the other checkout the same packages.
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

function ions(g::FourierGrid{2,T}) where {T}
    rng = Xoshiro(1)
    return map([(1, 1, 64, 0.8), (2, 4, 32, 0.1)]) do (q, m, per_cell, density)
        ps = ParticleSet{2,T}(per_cell * prod(g.n); q, m)
        foreach((x, L) -> x .= L .* rand!(rng, x), ps.x, g.L)
        foreach(v -> v .= T(sqrt(0.3 / m)) .* randn!(rng, v), ps.v)
        set_density_weight!(ps, density, g)
        return ps
    end
end

function build(mode; cells = 16, T = Float64)
    shape, options = MODES[mode]
    g = FourierGrid((cells, cells), (T(cells), T(cells)))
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
exchanges(mode) = haskey(something(MODES[mode][2], (;)), :electron_ion)

function measure(mode)
    st, species = build(mode)
    init!(st, species)
    advance!() = step!(st, species, DT)
    foreach(_ -> advance!(), 1:3)
    bytes = @allocated advance!()
    step = milliseconds(advance!)
    markers = sum(nparticles, species)
    receipt = if exchanges(mode)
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

# A number that changes with any bit of the state and of the last receipt or exact collision work,
# after three steps on 4 by 4 cells. The times of a step and of this report belong to the same case.
function observe(mode, T)
    st, species = build(mode; cells = 4, T)
    init!(st, species)
    try
        foreach(_ -> step!(st, species, DT), 1:3)
    catch err
        err isa ArgumentError || rethrow()
        println("$mode $T refused 0 0")
        return nothing
    end
    function diagnose()
        exchanges(mode) && return electron_ion_exchange_diagnostics(st, species)
        mode === :two_sided || return nothing
        return HybridPlasmaPIC.collisional_hybrid_collision_work(st, species)
    end
    receipt = diagnose()
    (; pe, B, E) = (MODES[mode][2] === nothing ? st : st.inner).fields
    arrays = (pe, B..., E..., (v for ps in species for v in ps.v)...)
    state = foldl((h, a) -> hash(a, h), arrays; init = hash(repr(receipt)))
    markers = sum(nparticles, species)
    step = 1e3 * milliseconds(() -> step!(st, species, DT)) / markers
    check = 1e3 * milliseconds(diagnose) / markers
    @printf("%s %s %x %.3f %.3f\n", mode, T, state, step, check)
end

function compare(checkout)
    script = `$(Base.julia_cmd()) --startup-file=no $(@__FILE__) observe`
    before, after = map((checkout, joinpath(@__DIR__, ".."))) do root
        map(split, readlines(addenv(script, "JULIA_PROJECT" => root)))
    end
    println("Microseconds per marker, before and after")
    println(rpad("mode", 13), rpad("type", 8), "        step              report")
    same = map(before, after) do old, new
        values = (old[4], new[4], old[5], new[5])
        println(rpad(new[1], 13), rpad(new[2], 8), join(map(x -> lpad(x, 10), values)))
        # Revisions before 6e856f50 refuse steps close to equilibrium.
        old[3] == "refused" && println("The older revision refuses a step of this row.")
        old[3] == "refused" || old[1:3] == new[1:3]
    end
    all(same) || error("The revisions reach different bits in rows $(findall(!, same))")
    println("All other states and receipts have the same bits.")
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
elseif ARGS == ["observe"]
    foreach(mode -> foreach(T -> observe(mode, T), (Float32, Float64)), keys(MODES))
elseif length(ARGS) == 1 && isdir(only(ARGS))
    compare(realpath(only(ARGS)))
else
    error("Usage: collisional_hybrid_steps.jl [profile MODE | CHECKOUT]")
end
