using Test, HybridPlasmaPIC, LinearAlgebra
@assert startswith(pathof(HybridPlasmaPIC), pwd())
@assert VERSION >= v"1.13" && Threads.nthreads() == BLAS.get_num_threads() == 1
println((;
    VERSION,
    cpu = Sys.CPU_NAME,
    threads = Threads.nthreads(),
    blas = BLAS.get_num_threads(),
    path = pathof(HybridPlasmaPIC),
))
include(joinpath(pwd(), "test", "support", "TestSupport.jl"))
module Replay end
src = joinpath(pwd(), "test", "raycon", "annulus_feedback.jl")
lines = readlines(src)
lines[only(
    findall(startswith("include("), lines[1:12]),
)] = "include(joinpath(pwd(),\"test\",\"models\",\"support\",\"saved_states.jl\"))"
first_repeated = findfirst(contains("Unchanged profiles repeat"), lines)
@assert startswith(lines[first_repeated], "@testset \"Unchanged profiles repeat")
@testset "Accepted previous physical policies and resonance" begin
    Base.include_string(Replay, join(lines[1:(first_repeated-1)], "\n"), src)
end
flush(stdout)
module Spatial
include(joinpath(pwd(), "benchmark", "raycon_resolved.jl"))
resolved_main()
end
flush(stdout)
include(joinpath(@__DIR__, "science.jl"))
println((; peak_bytes = Sys.maxrss()))
