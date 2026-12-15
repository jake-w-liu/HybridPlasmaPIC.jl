# One precision, profile and scratch policy per fresh process. Sys.maxrss()
# is a process high-water mark in bytes, including package load and compilation.
#
#   julia --project=. benchmark/collision_peak_memory.jl

include("collisions.jl")
using .CollisionResourceObservation: HOMOGENEOUS, LOCAL, REPEATS, workload

function peak_bytes(step::F) where {F}
    step()
    GC.gc()
    warm = Sys.maxrss()
    # Match the timing campaign's five timed calls and final allocation call.
    for _ = 1:(REPEATS+1)
        step()
    end
    return warm, Sys.maxrss()
end

function child(precision, label, mode)
    T = precision == "Float32" ? Float32 : precision == "Float64" ? Float64 : error(precision)
    mode in ("scratch", "default") || error("Unknown workspace policy $mode")
    trial = workload(T, label, mode == "scratch")
    warm, peak = peak_bytes(trial.step)
    @assert peak >= warm > 0
    println("PEAK ", warm, " ", peak)
end

function observe(T, label, mode)
    root = dirname(@__DIR__)
    julia = `$(Base.julia_cmd()) --startup-file=no --threads=1 --project=$root`
    output = read(`$julia $(@__FILE__) --child $(string(T)) $label $mode`, String)
    line = only(filter(startswith("PEAK "), split(output, '\n')))
    _, warm, peak = split(line)
    return (; warm_bytes = parse(Int, warm), peak_bytes = parse(Int, peak))
end

if isempty(ARGS)
    println((julia = VERSION, cpu = Sys.CPU_NAME, child_threads = 1, calls = REPEATS + 2))
    for T in (Float32, Float64), label in (HOMOGENEOUS..., LOCAL...)
        scratch = observe(T, label, "scratch")
        default = observe(T, label, "default")
        println((profile = label, precision = T, scratch = scratch, default = default))
    end
elseif length(ARGS) == 4 && ARGS[1] == "--child"
    child(ARGS[2], ARGS[3], ARGS[4])
else
    error("Use benchmark/collision_peak_memory.jl without arguments")
end
