# Julia 1.13+, in the environment of tools/cuda_tests.jl. Run outside MPI.
# Time complete synchronized calls, after warming both restart paths.
using HybridPlasmaPIC
import CUDA
include("../test/device/support/cuda_hybrid.jl")
CUDA.allowscalar(false)
CUDA.versioninfo()

device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
function setup(n, count)
    p = row(n, count)
    # Periodic, smooth and bounded independently of the number of cells.
    B = (fill(0.5, n), [sinpi(2i / n) / 32 for i = 1:n], [cospi(2i / n) / 16 for i = 1:n])
    ions = ParticleSet{1,Float64}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
    init!(
        cuda_hybrid_stepper(
            (n,),
            (Float64(n),),
            HybridModel(THERMAL),
            ions;
            dt = DT,
            B = map(device, B),
        ),
    )
end

function sample(f, name, trial)
    CUDA.synchronize()
    measured = @timed f()
    CUDA.synchronize()
    println((;
        name,
        trial,
        seconds = measured.time,
        host_bytes = measured.bytes,
        gpu_live = CUDA.used_memory(),
        process_peak = Sys.maxrss(),
    ))
    return measured.value
end

function compare(n, count, directory)
    println((; n, count, dt = DT, seed = :lattice))
    st = setup(n, count)
    raw = joinpath(directory, "raw")
    archive = joinpath(directory, "archive")
    function services(st)
        for (operation, name) in (
            (() -> cuda_hybrid_host_diagnostics(st), :diagnostics),
            (() -> save_checkpoint(raw, st), :save),
            (() -> load_checkpoint!(st, raw), :load),
            (() -> archive_run(archive, st; rng_seed = 0), :archive),
            (() -> load_archive!(st, archive), :resume),
        )
            for i = 0:3
                sample(operation, name, i)
            end
        end
    end
    step!(st)
    services(st)
    for i = 1:3
        st = sample(() -> setup(n, count), :setup, i)
    end
    step!(st)
    for i = 1:15
        sample(() -> step!(st), :step, i)
    end
    saved = cuda_hybrid_host_snapshot(st)
    services(st)
    @assert isequal(cuda_hybrid_host_snapshot(st), saved)
    d = cuda_hybrid_host_diagnostics(st)
    @assert d.divergence_max <= 1e-10
    println((; d.time, d.step, d.energy, d.divergence_max))
    if get(ENV, "HPIC_CUDA_TRACE", "") == "1"
        result = CUDA.@profile external = false step!(st)
        trace = result.device
        counts = Dict{Tuple{String,Int},Int}()
        for i in eachindex(trace.name)
            name = strip(trace.name[i])
            startswith(name, "[copy ") || continue
            key = (name, Int(trace.size[i]))
            counts[key] = get(counts, key, 0) + 1
        end
        isempty(counts) && error("no memory transfers captured")
        for ((direction, bytes), calls) in sort!(collect(counts); by = first)
            println((; direction, bytes, calls))
        end
        println((;
            activities = length(trace.name),
            device_ms = 1e3 * sum(trace.stop .- trace.start),
        ))
    end
end
mktempdir() do directory
    for (n, count) in ((64, 256), (4096, 65536))
        compare(n, count, directory)
    end
end
