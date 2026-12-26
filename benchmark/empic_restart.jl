# Complete electromagnetic trajectories through diagnostics, raw restart and archive replay.
# Supply model names, or run every model. shared_environment.jl pins the baseline dependencies.
# Each test compares every record, diagnostic and next step in fresh processes. Timings are
# observations for the same work. Peak bytes include Julia compilation and earlier models.
using HybridPlasmaPIC, FFTW, Random, Serialization
Threads.nthreads() == 1 || error("Use one Julia thread")
FFTW.set_num_threads(1)

const CASES = (
    pair_line = ((128,), Float64, CIC(), :shared),
    pair_plane = ((16, 16), Float32, TSC(), :per_species),
    pair_box = ((8, 8, 8), Float64, PCS(), :shared),
    controlled_line = ((32,), Float64, CIC(), nothing),
    controlled_plane = ((8, 8), Float32, TSC(), nothing),
    controlled_box = ((4, 4, 4), Float64, PCS(), nothing),
)
# The largest axial Fourier phase per step is π/8 at c = 1. A binary step
# also makes each source call add exactly 512 pairs until its last partial batch.
const STEP, BATCH = 1 / 1024, 512

function build(name)
    n, T, shape, namespace = CASES[name]
    D, rng = length(n), Xoshiro(42)
    g = FourierGrid(n, ntuple(_ -> one(T), D))
    count = namespace === nothing ? 512 : 4096
    species = map([(-1, 1), (1, 4)]) do (q, m)
        ps = ParticleSet{D,T}(count; q, m)
        for x in ps.x
            rand!(rng, x)
        end
        for v in ps.v
            randn!(rng, v)
            v ./= 8
        end
        ps.weight .= 1 / count
        offset = namespace === :per_species || q < 0 ? 0 : count
        ps.id .= (offset+1):(offset+count)
        ps
    end
    if namespace === nothing
        atol = (x = 1, v = 1, E = 1, B = 1, clock = 1e-6)
        control = (
            pair = :projected_euler_heun_v1,
            metric = :component_max_v1,
            domain = shape isa PCS ? :pcs_continuous_v1 : :cic_tsc_continuous_v1,
            atol = map(T, atol),
            rtol = map(_ -> zero(T), atol),
            h_min = T(STEP / 16),
            h_max = T(STEP / 2),
            max_trials = 256,
            max_force_evals = 10^7,
            max_deposits = 10^8,
            max_fft_calls = 10^5,
            max_report_cells = 10^7,
        )
        st = EMPIC(
            g,
            species;
            shape,
            c = one(T),
            species_dt = fill(T(STEP), 2),
            event_budget = 256,
            error_control = control,
        )
        fields = st
    else
        st = PairedEMPICStepper(
            g,
            species;
            shape,
            c = one(T),
            n_sub = 2,
            id_namespace = namespace,
            pair_capacity = 6BATCH + BATCH ÷ 2,
            birth_limit = BATCH,
            pair_rate = BATCH / STEP,
            pair_weight = 1 / count,
            velocity = (1 / 8, 1 / 4, 0),
            seed = 7,
            birth_tag = 3,
        )
        fields = st.inner
    end
    for i in CartesianIndices(n)
        fields.E[2][i] = sinpi(2 * (i[1] - 1) / n[1]) / 16
        fields.B[3][i] = fields.E[2][i]
    end
    namespace === nothing ? init_empic!(st, species) : init!(st, species)
    return st, species
end

advance!(st::PairedEMPICStepper, species) = step!(st, species, STEP)
advance!(st::EMPIC, species) = step_empic!(st, species, STEP)
diagnose(st, species) = electromagnetic_diagnostics(st, species)
include("source_restart.jl")

cost(t) = (ms = 1000 * t.time, bytes = t.bytes)
function measure(name, directory)
    build(name)
    setup = @timed build(name)
    st, species = setup.value
    advance!(st, species)
    steps = map(1:5) do _
        cost(@timed advance!(st, species))
    end
    diagnose(st, species)
    report = @timed diagnose(st, species)
    if st isa PairedEMPICStepper
        source = report.value.source
        source.born == 6BATCH && source.remaining == BATCH ÷ 2 || error("wrong pair count")
    else
        iszero(report.value.accounting_defect) || error("energy accounting changed")
    end
    println((; name, setup = cost(setup), steps, diagnostics = cost(report)))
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
    archive_run(path * ".archive", st, species; rng_seed = 7)
    advance!(st, species)
    if st isa PairedEMPICStepper
        source = diagnose(st, species).source
        iszero(source.remaining) && source.last_birth.born == BATCH ÷ 2 ||
            error("wrong final batch")
    end
    save_checkpoint(path * ".next", st, species)
    return nothing
end

known(name) = haskey(CASES, Symbol(name))
if length(ARGS) >= 3 && ARGS[1] in ("measure", "replay") && all(known, ARGS[3:end])
    operation = ARGS[1] == "measure" ? measure : replay
    foreach(name -> operation(Symbol(name), ARGS[2]), ARGS[3:end])
elseif all(known, ARGS)
    compare(isempty(ARGS) ? collect(string.(keys(CASES))) : ARGS)
else
    error("Usage: empic_restart.jl [NAME...] with names $(keys(CASES))")
end
