# Use the environment of tools/cuda_tests.jl outside MPI. Run "write <dir>"
# followed by "read <dir>" in a fresh process. "measure" times the public
# operations and optionally traces transfers with HPIC_CUDA_TRACE=1.
# HPIC_PHYSICAL_COULOMB=1 selects the new physical self and reuse rates.
using HybridPlasmaPIC
using Serialization: serialize, deserialize
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() ||
    error("A physical NVIDIA device and cuFFT are required")
CUDA.allowscalar(false)
include("../test/device/support/cuda_collision_statistics.jl")
snapshot(st) = cuda_electrostatic_host_snapshot(st)
diagnostics(st) = cuda_electrostatic_host_diagnostics(st)

function write_history(raw, channel, shape)
    st = collision_restart(channel, shape)
    init!(st) # The first nonzero epoch guards against restarting the stream at epoch zero.
    step!(step!(st))
    @assert st.coulomb.transfer.epoch == 1
    @assert st.coulomb.total_pair_events == 12
    @assert maximum(abs, snapshot(st).fields.Ex) > 0
    save_checkpoint(raw, st)
    archive_run(raw * ".archive", st; rng_seed = COLLISION_SEED)
    future = map(1:2) do _
        step!(st)
        (snapshot(st), diagnostics(st))
    end
    @assert first(future)[1].fields != last(future)[1].fields
    serialize(raw * ".next", future)
    println((;
        mode = :write,
        channel,
        shape,
        st.counts,
        st.step,
        epoch = st.coulomb.transfer.epoch,
    ))
end

function check_state(st, expected)
    # A different runtime records its own provenance. All payload data,
    # including both field leaves and all signed receipts, must agree.
    found = snapshot(st)
    @assert isequal(merge(found, (; runtime = expected.runtime)), expected)
    return found.runtime
end

function read_history(raw, channel, shape)
    saved = deserialize(raw)
    future = deserialize(raw * ".next")
    for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, raw * ".archive"))
        st = collision_restart(channel, shape; empty = true)
        @assert all(iszero, st.counts)
        restore!(st, path)
        runtime = check_state(st, saved)
        for (expected, report) in future
            step!(st)
            check_state(st, expected)
            @assert isequal(diagnostics(st), report)
        end
        println((;
            mode = :read,
            reader = string(restore!),
            channel,
            shape,
            saved.schema,
            st.counts,
            st.step,
            from = saved.runtime.cuda,
            to = runtime.cuda,
        ))
    end
end

function sample(operation, n, name, trial)
    CUDA.synchronize()
    measurement = @timed begin
        result = operation()
        CUDA.synchronize()
        result
    end
    println((;
        n,
        name,
        trial,
        seconds = measurement.time,
        host_bytes = measurement.bytes,
        gpu_live = CUDA.used_memory(),
        process_peak = Sys.maxrss(),
    ))
    return measurement.value
end

function trace_step(st, n)
    result = CUDA.@profile external = false step!(st)
    trace = result.device
    counts = Dict{Tuple{String,Int},Int}()
    for i in eachindex(trace.name)
        name = strip(trace.name[i])
        startswith(name, "[copy ") || continue
        key = (name, Int(trace.size[i]))
        counts[key] = get(counts, key, 0) + 1
    end
    isempty(counts) && error("CUPTI recorded no copy activity")
    for ((direction, bytes), calls) in sort!(collect(counts); by = first)
        println((; n, direction, bytes, calls))
    end
    println((;
        n,
        activities = length(trace.name),
        device_ms = 1e3 * sum(trace.stop .- trace.start),
    ))
end

function measure(n, directory)
    raw = joinpath(directory, "raw")
    archive = joinpath(directory, "archive")
    physical = get(ENV, "HPIC_PHYSICAL_COULOMB", "") == "1"
    setup() = collision_chains(n, COLLISION_SEED; self = (3.0, 5.0), physical)
    println((; n, rows = 7n, dt = COLLISION_DT, seed = COLLISION_SEED, shape = :TSC, physical))
    st = sample(setup, n, :setup, 0)
    sample(() -> step!(st), n, :step, 0)
    for i = 1:3
        st = sample(setup, n, :setup, i)
    end
    step!(st)
    for i = 1:9
        sample(() -> step!(st), n, :step, i)
    end
    saved = snapshot(st)
    report = diagnostics(st)
    @assert saved.step == 10
    @assert report.projected_gauss_error <= 1e-10
    @assert saved.coulomb_source.phase.total_triplets >= n
    @assert saved.coulomb_source.phase.cross.total_pair_events >= 5n
    println((;
        n,
        saved.step,
        gauss = Float64(report.projected_gauss_error),
        energy = Float64(report.total_energy),
        triplets = st.coulomb.total_triplets,
        cross_pairs = st.coulomb.cross.total_pair_events,
    ))
    for (name, operation) in (
        (:diagnose, () -> diagnostics(st)),
        (:save, () -> save_checkpoint(raw, st)),
        (:load, () -> load_checkpoint!(st, raw)),
        (:archive, () -> archive_run(archive, st; rng_seed = COLLISION_SEED)),
        (:resume, () -> load_archive!(st, archive)),
    )
        for i = 0:3
            sample(operation, n, name, i)
        end
        @assert isequal(snapshot(st), saved)
    end
    @assert isequal(diagnostics(st), report)
    get(ENV, "HPIC_CUDA_TRACE", "") == "1" && trace_step(st, n)
    return nothing
end

CUDA.versioninfo()
println((; julia = VERSION, threads = Threads.nthreads(), cuda = Base.pkgversion(CUDA)))
if ARGS == ["measure"]
    mktempdir() do directory
        for n in (64, 4096)
            measure(n, directory)
        end
    end
elseif ARGS == ["measure-pairs"]
    # Warm both policies in this process. Alternate their order to keep
    # clock drift separate from a consistent change in synchronized cost.
    for pair = 0:6
        for mode in (isodd(pair) ? ("1", "0") : ("0", "1"))
            withenv("HPIC_PHYSICAL_COULOMB" => mode) do
                println((; pair, mode))
                mktempdir() do directory
                    for n in (64, 4096)
                        measure(n, directory)
                    end
                end
                flush(stdout)
            end
        end
    end
elseif length(ARGS) == 2 && first(ARGS) in ("write", "read")
    mode, directory = ARGS
    if mode == "write"
        ispath(directory) && error("Provide a new directory for the checkpoint writer")
        mkpath(directory)
    end
    channels =
        get(ENV, "HPIC_PHYSICAL_COULOMB", "") == "1" ? (:physical,) : (:self, :matched, :reuse)
    for channel in channels, shape in (CIC(), TSC())
        raw = joinpath(directory, "$(channel)_$(nameof(typeof(shape))).raw")
        mode == "write" ? write_history(raw, channel, shape) : read_history(raw, channel, shape)
    end
else
    error("Expected measure, measure-pairs or write|read <directory>")
end
