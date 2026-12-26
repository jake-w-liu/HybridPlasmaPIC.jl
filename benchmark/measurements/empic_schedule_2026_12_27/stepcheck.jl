# Use a new output directory and unmodified measure directories from
# empic_schedule_audit.jl. The caller may give multiple generations.
if Sys.iswindows()
    thread = ccall((:GetCurrentThread, "kernel32"), Ptr{Cvoid}, ())
    previous =
        ccall((:SetThreadAffinityMask, "kernel32"), UInt, (Ptr{Cvoid}, UInt), thread, UInt(1) << 3)
    iszero(previous) && error("Could not select logical CPU 3")
end
const directory = only(ARGS)
empty!(ARGS)
append!(ARGS, ["replay", directory])
include("../../empic_schedule_audit.jl")

function followup(policy)
    profile = (EMPIC1D, policy, :two)
    path = joinpath(directory, label(profile))
    function sample()
        run = build(profile)
        step_empic!(run..., DT)
        steps = [stamp(@timed step_empic!(run..., DT)) for _ = 1:7]
        step_empic!(run..., DT / 2)
        change!(run, policy)
        d = @timed diagnose(run...)
        same(deserialize(path * ".diagnostics"), d.value) || error("diagnostic mismatch")
        same(deserialize(path), H._checkpoint_state(run...)) || error("trajectory mismatch")
        return (;
            step = sort(getproperty.(steps, :ms))[4],
            bytes = sort(getproperty.(steps, :bytes))[4],
            diagnostic = d.time * 1000,
            diagnostic_bytes = d.bytes,
        )
    end
    foreach(_ -> sample(), 1:3)
    GC.gc(true)
    samples = [sample() for _ = 1:21]
    println((; policy, samples))
    for op in keys(first(samples))
        println((; policy, op, median = sort(getproperty.(samples, op))[11]))
    end
end
foreach(followup, (:legacy, :dividing))
