# One serial Case 50 profile. study.py launches the writer and reader separately.
using FFTW, HybridPlasmaPIC, LinearAlgebra, Serialization, Statistics
VERSION >= v"1.13" || error("Julia 1.13 or newer is required")
Threads.nthreads() == 1 || error("run this study on one Julia compute thread")
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
const repository = abspath(ARGS[1])
const expected_source = realpath(joinpath(ARGS[2], "src", "HybridPlasmaPIC.jl"))
@assert samefile(pathof(HybridPlasmaPIC), expected_source)
include(joinpath(repository, "validation", "50_coupled_error_control", "run.jl"))
println((;
    VERSION,
    kernel = Sys.KERNEL,
    arch = Sys.ARCH,
    cpu = Sys.CPU_NAME,
    threads = Threads.nthreads(),
    fftw = FFTW.get_num_threads(),
    blas = BLAS.get_num_threads(),
    fftw_version = Base.pkgversion(FFTW),
    source = expected_source,
    project = Base.active_project(),
))

# Limit compilation only in this orchestration module. Leave the solver and RK4
# oracle under the same optimization policy for every profile.
module Study
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
using HybridPlasmaPIC, Serialization
using Main:
    _COUPLED_SETTING,
    _COUPLED_PROFILES,
    _COUPLED_LIMITS,
    _coupled_model,
    _coupled_fields,
    _coupled_state,
    _state_bits,
    _record_continuation,
    _continuation_matches,
    _periodic_plasma,
    _spline,
    _continuous_motion,
    _state_difference,
    _root_mean_square

const folder = abspath(ARGS[3])
const phase = ARGS[4]
const name = Symbol(ARGS[5])
const h = parse(Float64, ARGS[6])
const warm = parse(Int, ARGS[7])
const problem = _COUPLED_PROFILES[name]
const duration = _COUPLED_SETTING.duration
const next_dt = 1 / 64
const logpath = joinpath(folder, phase * ".tsv")
@assert h in _COUPLED_SETTING.steps && phase in ("writer", "reader") && warm >= 1
start() = _coupled_model(problem, duration; h_max = h)
stamp(kind, r) = joinpath(folder, "$(r)-$kind")
open(logpath, "w") do io
    println(
        io,
        "sample\toperation\tseconds\tbytes\tgc_seconds\tcompile_seconds\tprocess_peak_bytes",
    )
end

function timed(f, r, op)
    t = @timed f()
    open(logpath, "a") do io
        row = (r, op, t.time, t.bytes, t.gctime, t.compile_time, Sys.maxrss())
        println(io, join(row, "\t"))
    end
    return t.value
end

function observe(st, species, r)
    d = timed(() -> electromagnetic_diagnostics(st, species), r, "diagnostics")
    if st isa PlanarNGPEMPICStepper
        receipt = timed(() -> charge_conservation_residual(st; details = true), r, "continuity")
        @assert receipt.absolute <= receipt.bound
        report = d.last_ngp_macro
        @assert d.clock.source_time == duration
        @assert report.work.total_defect ==
                report.work.field_defect + report.work.particle_defect + report.work.coupling_defect
        return (
            length(report.accepted),
            length(report.rejected),
            sum(row -> length(row.crossings), report.accepted),
            d.costs,
        )
    end
    @assert iszero(d.accounting_defect) && d.source_time == duration
    report = d.last_error_control_report
    different = count(row -> row.low.fields.rho_np1 != row.high.fields.rho_np1, report.intervals)
    @assert different > 0
    observation = timed(
        () -> empic_error_effectivity(st, species; interval = :, refinements = 3),
        r,
        "effectivity",
    )
    @assert length(observation.observations) == length(report.intervals)
    @assert observation.costs.reference.trials == 14 * length(report.intervals)
    return (length(report.intervals), length(report.rejections), different, d.cumulative_costs)
end

function write_trial(r)
    st, species = timed(start, r, "build_init")
    timed(() -> step_empic!(st, species, duration), r, "advance")
    endpoint = _coupled_state(species, _coupled_fields(st))
    before = _state_bits(st, species)
    n, declined, events, costs = observe(st, species, r)
    raw, archive = stamp("raw", r), stamp("archive", r)
    timed(() -> save_checkpoint(raw * ".state", st, species), r, "save_raw")
    timed(() -> archive_run(archive, st, species; rng_seed = 1), r, "save_archive")
    @assert _state_bits(st, species) == before
    write(raw * ".arrays", before)
    timed(() -> step_empic!(st, species, next_dt), r, "advance_next")
    timed(() -> _record_continuation(stamp("expected", r), st, species), r, "record_next")
    open(joinpath(folder, "receipts.tsv"), "a") do io
        row =
            (r, n, declined, events, values(costs)..., filesize(raw * ".state"), filesize(archive))
        println(io, join(row, "\t"))
    end
    println((; name, r, h, n, declined, events, costs))
    flush(stdout)
    return endpoint
end

function read_trial(r, kind)
    st, species = timed(start, r, "build_$kind")
    if kind == "raw"
        timed(() -> load_checkpoint!(st, species, stamp("raw", r) * ".state"), r, "load_raw")
    else
        timed(() -> load_archive!(st, species, stamp("archive", r)), r, "load_archive")
    end
    # Compare all stored values, including the replay history and signed zeros.
    # Keep independent verification files outside the timed restore and advance.
    actual = stamp("readback", r)
    _record_continuation(actual, st, species)
    @assert _continuation_matches(name, kind * "_load", actual, stamp("raw", r))
    timed(() -> step_empic!(st, species, next_dt), r, "advance_$kind")
    _record_continuation(actual, st, species)
    @assert _continuation_matches(name, kind * "_next", actual, stamp("expected", r))
    flush(stdout)
end

function writer()
    open(joinpath(folder, "receipts.tsv"), "w") do io
        println(
            io,
            "sample\taccepted\trefused\tjumps_or_different_charges\ttrials\tforces" *
            "\tdeposits\ttransforms\treport_cells\traw_bytes\tarchive_bytes",
        )
    end
    first_endpoint = nothing
    for r = 0:warm
        GC.gc()
        endpoint = write_trial(r)
        if r == 0
            first_endpoint = endpoint
        else
            @assert isequal(endpoint, first_endpoint)
        end
    end
    # Keep reference computation after the operational measurements.
    st, species = start()
    initial = _coupled_state(species, _coupled_fields(st))
    plasma = _periodic_plasma(
        species,
        problem.n,
        problem.L,
        _spline(problem.shape);
        relativistic = problem.relativistic,
    )
    n = _COUPLED_SETTING.reference_steps
    coarse = timed(() -> _continuous_motion(plasma, initial, duration, n), -1, "oracle_coarse")
    fine = timed(() -> _continuous_motion(plasma, initial, duration, 2n), -1, "oracle_fine")
    distance(x) = _root_mean_square(_state_difference(x, fine, problem.L))
    miss, uncertainty = distance(first_endpoint), distance(coarse)
    open(joinpath(folder, "reference.tsv"), "w") do io
        println(io, "endpoint_error\treference_change")
        println(io, join((miss, uncertainty), "\t"))
    end
    @assert isfinite(miss) && miss > 0
    @assert uncertainty <= _COUPLED_LIMITS.reference * miss
end

if phase == "writer"
    writer()
else
    for r = 0:warm
        for kind in (iseven(r) ? ("raw", "archive") : ("archive", "raw"))
            GC.gc()
            read_trial(r, kind)
        end
    end
end
println((; name, phase, completed = warm + 1, process_peak = Sys.maxrss()))
end
