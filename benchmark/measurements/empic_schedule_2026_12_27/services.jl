# Use a new output directory and unmodified measure directories from
# empic_schedule_audit.jl. The caller may give multiple generations.
if Sys.iswindows()
    thread = ccall((:GetCurrentThread, "kernel32"), Ptr{Cvoid}, ())
    previous =
        ccall((:SetThreadAffinityMask, "kernel32"), UInt, (Ptr{Cvoid}, UInt), thread, UInt(1) << 3)
    iszero(previous) && error("Could not select logical CPU 3")
end
length(ARGS) >= 2 || error("provide a new output directory and one or more saved suites")
const output = first(ARGS)
const writers = ARGS[2:end]
mkdir(output)
empty!(ARGS)
append!(ARGS, ["replay", first(writers)])
include("../../empic_schedule_audit.jl")
for (i, directory) in enumerate(writers[2:end])
    println((; writer = i + 1))
    replay_all(directory)
end

function cost_probe(profile)
    path = joinpath(first(writers), label(profile))
    expected = deserialize(path)
    source = build(profile)
    load_checkpoint!(source..., path)
    written = joinpath(output, label(profile))
    function once()
        to = build(profile)
        t = @timed load_checkpoint!(to..., path)
        same(expected, H._checkpoint_state(to...)) || error("Reader mismatch")
        s = @timed save_checkpoint(written, source...)
        same(expected, deserialize(written)) || error("Writer mismatch")
        return (; load = stamp(t), save = stamp(s))
    end
    for _ = 1:3
        once()
    end
    GC.gc()
    samples = [once() for _ = 1:21]
    println((; profile = label(profile), input = bytes2hex(open(sha256, path))))
    println(samples)
    for k in (:load, :save)
        results = getproperty.(samples, k)
        println((;
            op = k,
            median_ms = sort(getproperty.(results, :ms))[11],
            median_bytes = sort(getproperty.(results, :bytes))[11],
        ))
    end
end

for policy in (:legacy, :dividing)
    cost_probe((EMPIC1D, policy, :two))
end
