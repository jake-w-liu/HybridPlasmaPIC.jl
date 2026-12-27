# On Windows use the same logical processor in both Julia processes.
include("timing.jl")
function pinned()
    thread = ccall((:GetCurrentThread, "kernel32"), Ptr{Cvoid}, ())
    mask = ccall((:SetThreadAffinityMask, "kernel32"), UInt, (Ptr{Cvoid}, UInt), thread, UInt(1))
    !iszero(mask) || error("Cannot set benchmark affinity")
    try
        println((; logical_cpu = ccall((:GetCurrentProcessorNumber, "kernel32"), UInt32, ())))
        main()
    finally
        ccall((:SetThreadAffinityMask, "kernel32"), UInt, (Ptr{Cvoid}, UInt), thread, mask)
    end
end
pinned()
if only(ARGS) == "after"
    include("clock.jl")
end
