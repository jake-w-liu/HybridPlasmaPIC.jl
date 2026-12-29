# Run in fresh processes on both revisions with the same writer directory.
push!(ARGS, "setup")
include("../dual.jl")
@testset "Refuse a stale pressure before replaying obsolete ray solvers" begin
    for cfg in POLICY
        T = cfg[1]
        file = joinpath(OUT, "a190-" * string(T))
        st = simulation(cfg...)
        load_checkpoint!(st, file * ".raw")
        before = H._checkpoint_state(st)
        for pass = 1:2
            GC.gc()
            r = @timed try
                load_checkpoint!(st, file * ".bad")
                nothing
            catch err
                err isa ArgumentError || rethrow()
                err.msg
            end
            @test r.value !== nothing
            println((; T, pass, r.time, r.bytes, r.gctime, reason = r.value, peak = Sys.maxrss()))
            flush(stdout)
            @test same(before, H._checkpoint_state(st))
        end
        load_archive!(st, file * ".arc")
        @test same(before, H._checkpoint_state(st))
    end
end
