# Restrict only this single-threaded Julia worker.
@assert Sys.iswindows() && VERSION == v"1.13.5" && Threads.nthreads() == 1
let mask = UInt(1) << 4
    handle = ccall((:GetCurrentProcess, "kernel32"), stdcall, Ptr{Cvoid}, ())
    ok = ccall(
        (:SetProcessAffinityMask, "kernel32"),
        stdcall,
        Cint,
        (Ptr{Cvoid}, UInt),
        handle,
        mask,
    )
    @assert ok != 0
    own = Ref{UInt}()
    system = Ref{UInt}()
    ok = ccall(
        (:GetProcessAffinityMask, "kernel32"),
        stdcall,
        Cint,
        (Ptr{Cvoid}, Ref{UInt}, Ref{UInt}),
        handle,
        own,
        system,
    )
    @assert ok != 0 && own[] == mask
    @show own[] system[]
end
