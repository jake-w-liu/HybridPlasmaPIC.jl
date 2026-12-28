using LinearAlgebra, FFTW, Serialization
@assert VERSION == v"1.13.5"
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
const base = abspath(ENV["HPIC_ORDER_OUTPUT"])
include(joinpath(pwd(), "validation", "50_coupled_error_control", "run.jl"))
@assert startswith(normpath(pathof(HybridPlasmaPIC)), joinpath(pwd(), "src"))
println((
    VERSION,
    Threads.nthreads(),
    pathof(HybridPlasmaPIC),
    BLAS.get_num_threads(),
    FFTW.get_num_threads(),
    Sys.maxrss(),
))
flush(stdout)
module Replay
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
using HybridPlasmaPIC, Serialization
using Main:
    _COUPLED_SETTING,
    _COUPLED_PROFILES,
    _coupled_model,
    _coupled_fields,
    _coupled_state,
    _state_bits,
    _coupled_difference,
    _record_continuation,
    _continuation_matches,
    base
const duration = _COUPLED_SETTING.duration
const mode = only(ARGS)
function timed(f, profile, trial, op)
    t = @timed f()
    open(joinpath(base, "replaycost.tsv"), "a") do io
        println(
            io,
            join(
                (mode, profile, trial, op, t.time, t.bytes, t.gctime, t.compile_time, Sys.maxrss()),
                "\t",
            ),
        )
    end
    return t.value
end
start(name) = _coupled_model(_COUPLED_PROFILES[name], duration)
function writer(name, directory)
    for trial = 1:2
        s, p = timed(() -> start(name), name, trial, "setup")
        timed(() -> step_empic!(s, p, duration), name, trial, "step")
        timed(() -> electromagnetic_diagnostics(s, p), name, trial, "diagnostics")
        raw = joinpath(directory, "raw$trial")
        archive = joinpath(directory, "archive$trial")
        timed(() -> save_checkpoint(raw, s, p), name, trial, "checkpoint")
        timed(() -> archive_run(archive, s, p; rng_seed = 1), name, trial, "archive")
        schema = deserialize(raw).schema_version
        println((;
            name,
            trial,
            schema,
            raw_bytes = filesize(raw),
            archive_bytes = filesize(archive),
        ))
        flush(stdout)
        if trial == 2
            timed(() -> step_empic!(s, p, duration), name, trial, "next")
            _record_continuation(joinpath(directory, "expected"), s, p)
        end
    end
end
function reader(name, other, directory)
    for (kind, load!) in (("raw", load_checkpoint!), ("archive", load_archive!))
        for trial = 1:2
            path = joinpath(directory, kind * string(trial))
            s, p = start(name)
            timed(() -> load!(s, p, path), name, trial, kind)
            if trial == 2
                timed(() -> step_empic!(s, p, duration), name, trial, kind * "_next")
                _record_continuation(path * ".continued", s, p)
                @assert _continuation_matches(
                    name,
                    kind,
                    path * ".continued",
                    joinpath(directory, "expected"),
                )
            end
        end
        s, p = start(other)
        a = joinpath(directory, "before_" * kind)
        b = joinpath(directory, "after_" * kind)
        _record_continuation(a, s, p)
        refused = false
        try
            load!(s, p, joinpath(directory, kind * "2"))
        catch e
            e isa ArgumentError || rethrow()
            println((; name, other, kind, reason = e.msg))
            refused = true
        end
        @assert refused
        _record_continuation(b, s, p)
        @assert _continuation_matches(other, "unchanged_" * kind, b, a)
        flush(stdout)
    end
end
for (name, other) in
    ((:plane_cic, :icn_plane_cic), (:box_pcs, :icn_box_pcs), (:line_ngp, :event_line_ngp))
    directory = mkpath(joinpath(base, "replay", string(name)))
    mode == "writer" ? writer(name, directory) : reader(name, other, directory)
    GC.gc()
end
end
