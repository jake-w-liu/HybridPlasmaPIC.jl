using HybridPlasmaPIC, Test, FFTW, LinearAlgebra, Serialization
@assert VERSION >= v"1.13" && Threads.nthreads() == BLAS.get_num_threads() == 1
FFTW.set_num_threads(1)
const partial =
    joinpath(pwd(), "benchmark/measurements/raycon_feedback_2026_12_28/transport/partial")

push!(ARGS, "read")
include(joinpath(partial, "dual.jl"))
flush(stdout)
@testset "A203 independent prior trajectory and refused stale reads" begin
    for cfg in POLICY
        T, full, deposition = cfg
        base = joinpath(ENV["RAYCON_PRIOR"], "a190-" * string(T))
        current = joinpath(ENV["RAYCON_STUDY"], "a190-" * string(T))
        prev = deserialize(base * ".raw")
        final = deserialize(base * ".final")
        revised = deserialize(current * ".raw")
        @test !same(prev, revised)
        @test prev.time == revised.time && prev.step == revised.step
        # The first ramp is in the history. Load an accepted earlier
        # trajectory, then continue through the clipping boundary.
        for (reader, suffix) in ((load_checkpoint!, ".raw"), (load_archive!, ".arc"))
            st = simulation(cfg...)
            timing = @timed reader(st, base * suffix)
            @test same(H._checkpoint_state(st), prev)
            @test_throws ArgumentError load_checkpoint!(st, base * ".bad")
            @test same(H._checkpoint_state(st), prev)
            for k = 3:length(DURATIONS)
                opening = physical(st)
                step!(st, st.owners, HSTEP * DURATIONS[k])
                check_dose(st, k, opening, full)
            end
            @test same(H._checkpoint_state(st), final)
            println((; T, deposition, reader, timing.time, timing.bytes, peak = Int(Sys.maxrss())))
            flush(stdout)
        end
    end
end
include(joinpath(partial, "joint.jl"))
println((; peak = Int(Sys.maxrss())))
