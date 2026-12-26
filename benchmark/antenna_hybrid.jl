# julia --startup-file=no --threads=1 --project=. benchmark/antenna_hybrid.jl
# Use shared_environment.jl for comparisons with baseline checkouts. The
# common harness compares every saved value, so use "reciprocal scheduled"
# when a baseline predates the prescribed opening field (schema 14).
module AntennaHybridCampaign
using HybridPlasmaPIC, FFTW, Serialization
Threads.nthreads() == 1 || error("Use one Julia thread")
FFTW.set_num_threads(1)
include("source_restart.jl")

# Four ions per cell. With unit guide field and density the largest Hall
# frequency k_max^2 gives h*k_max^2 = 1 before magnetic subcycling.
const CELLS = 256
const MARKERS = 4 * CELLS
const STEP = 1 / (CELLS ÷ 2)^2
const PULSE = (times = STEP .* (0, 2, 4, 8), gains = (1, 1, -1, -1))
const TANK = (energy = 1 // 8, polarity = 1)
const POWER = (times = STEP .* (0, 2, 4), powers = (0, 1, 0))
const CASES = (
    prescribed = (;),
    reciprocal = (; reservoir = TANK),
    scheduled = (; reservoir = TANK, reservoir_power = POWER),
)

function build(name)
    g = FourierGrid((CELLS,), (2pi,))
    ions = ParticleSet{1,Float64}(MARKERS)
    load_lattice!(ions, (0.0,), g.L, (MARKERS,))
    set_density_weight!(ions, 1.0, g)
    ions.v[2] .= sin.(ions.x[1]) ./ 32
    nodes = (0:CELLS-1) .* g.dx[1]
    field = (zeros(CELLS), sin.(nodes) ./ 8, zeros(CELLS))
    model = HybridModel(TransportElectrons(5 / 3); η = 1 / 64)
    st = AntennaHybridStepper(g, model, field; envelope = PULSE, CASES[name]...)
    fill!(st.inner.fields.B[1], 1)
    st.inner.fields.B[3] .= cos.(nodes) ./ 8
    fill!(st.inner.fields.pe, 1 / 4)
    return init!(st, ions), ions
end

advance!(st, ions) = step!(st, ions, STEP; NB = 2)
diagnose(st, ions) = antenna_work(st)

function check(name, st, state, work)
    # The final interval has gain -1. The guide field and the launch
    # profile give an initially positive projection of B onto curl(E).
    work.last_envelope_integral == -STEP && work.last > 0 ||
        error("Expected magnetic gain after pulse reversal")
    before = name === :prescribed ? state.prescribed_before : state.reservoir.before
    energy(B) = sum(Rational{BigInt}(b)^2 for component in B for b in component)
    delta = energy(state.fields.B) - energy(before)
    work.last == Rational{BigInt}(st.inner.g.dx[1]) * delta / 2 ||
        error("The signed work disagrees with the represented fields")
    if name !== :prescribed
        # The triangle of base 4h and height one has been fully delivered.
        supplied = name === :scheduled ? 2 * Rational{BigInt}(STEP) : 0
        work.reservoir_energy + work.total == TANK.energy + supplied ||
            error("The reservoir balance does not close")
    end
    return nothing
end

cost(t) = (
    ms = 1000 * t.time,
    bytes = t.bytes,
    allocations = Base.gc_alloc_count(t.gcstats),
    compile_ms = 1000 * (t.compile_time + t.recompile_time),
)

function measure(name, directory)
    path = joinpath(directory, string(name))
    archive = path * ".archive"
    warm = build(name)
    advance!(warm...)
    diagnose(warm...)
    save_checkpoint(path, warm...)
    archive_run(archive, warm...; rng_seed = 0)
    load_checkpoint!(build(name)..., path)
    load_archive!(build(name)..., archive)
    setup = @timed build(name)
    st, ions = setup.value
    first = @timed advance!(st, ions)
    antenna_work(st).last < 0 || error("Expected magnetic loss before pulse reversal")
    steps = map(1:5) do _
        cost(@timed advance!(st, ions))
    end
    report = @timed diagnose(st, ions)
    saved = @timed save_checkpoint(path, st, ions)
    archived = @timed archive_run(archive, st, ions; rng_seed = 0)
    resumed = build(name)
    loaded = @timed load_checkpoint!(resumed..., path)
    restored = @timed load_archive!(resumed..., archive)
    state = deserialize(path)
    check(name, st, state, report.value)
    println((; name, setup = cost(setup), first = cost(first), steps, report = cost(report)))
    println((; name, save = cost(saved), load = cost(loaded), raw_bytes = filesize(path)))
    println((; name, archive = cost(archived), restore = cost(restored), bytes = filesize(archive)))
    println((; name, schema = state.schema_version, peak_bytes = Sys.maxrss()))
    flush(stdout)
    serialize(path * ".diagnostics", report.value)
    advance!(st, ions)
    save_checkpoint(path * ".next", st, ions)
    return nothing
end

known(name) = haskey(CASES, Symbol(name))
if length(ARGS) >= 3 && ARGS[1] in ("measure", "replay") && all(known, ARGS[3:end])
    operation = ARGS[1] == "measure" ? measure : replay
    foreach(name -> operation(Symbol(name), ARGS[2]), ARGS[3:end])
elseif all(known, ARGS)
    names = isempty(ARGS) ? collect(string.(keys(CASES))) : ARGS
    compare(names; cells = CELLS, particles = MARKERS, step = STEP)
else
    error("Usage: antenna_hybrid.jl [NAME...] with names $(keys(CASES))")
end
end
