using Test
const mode = only(ARGS)
mode in ("write", "read") || error("write or read")
include(joinpath(pwd(), "benchmark", "raycon_history.jl"))
println((;
    VERSION,
    CPU = Sys.CPU_NAME,
    threads = Threads.nthreads(),
    blas = BLAS.get_num_threads(),
    source = pathof(H),
))
@testset "Independent whole live trajectories $mode" begin
    for ions in (false, true)
        dir = joinpath(ENV["RAYCON_STUDY"], ions ? "live-i" : "live-e")
        println((; mode, ions, dir))
        @testset "128 steps, ions=$ions" begin
            mode == "write" ? write_history(dir, ions) : read_history(dir, (), ions)
        end
    end
end
module Paired
include(joinpath(@__DIR__, "pulses.jl"))
end
println((; peak_bytes = Sys.maxrss()))
