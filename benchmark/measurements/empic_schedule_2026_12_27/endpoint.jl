# Julia --startup-file=no -t1. The arguments must be unmodified output
# directories of empic_schedule_audit.jl measure. Time restores from the
# first writer after checking continuation in both formats for each writer.
if Sys.iswindows()
    thread = ccall((:GetCurrentThread, "kernel32"), Ptr{Cvoid}, ())
    previous =
        ccall((:SetThreadAffinityMask, "kernel32"), UInt, (Ptr{Cvoid}, UInt), thread, UInt(1) << 5)
    iszero(previous) && error("Could not select logical CPU 5")
end
const writers = copy(ARGS)
empty!(ARGS)
append!(ARGS, ["replay", first(writers)])
include("../../empic_schedule_audit.jl")
for (i, directory) in enumerate(writers[2:end])
    println((; writer = i + 1))
    replay_all(directory)
end

function check_cost(profile)
    path = joinpath(first(writers), label(profile))
    expected = deserialize(path)
    function observe(reader, file)
        to = build(profile)
        t = @timed reader(to..., file)
        same(expected, H._checkpoint_state(to...)) || error("Reader mismatch")
        return stamp(t)
    end
    for (reader, file) in ((load_checkpoint!, path), (load_archive!, path * ".archive"))
        for _ = 1:3
            observe(reader, file)
        end
        GC.gc()
        samples = [observe(reader, file) for _ = 1:21]
        println((; profile = label(profile), reader, input = bytes2hex(open(sha256, file))))
        println(samples)
        println((;
            median_ms = sort(getproperty.(samples, :ms))[11],
            median_bytes = sort(getproperty.(samples, :bytes))[11],
            peak_bytes = Sys.maxrss(),
        ))
        flush(stdout)
    end
end

for profile in PROFILES
    profile[2] === :persistent && check_cost(profile)
end
