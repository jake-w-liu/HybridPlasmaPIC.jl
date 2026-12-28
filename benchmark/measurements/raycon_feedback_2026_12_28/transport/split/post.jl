using HybridPlasmaPIC, Test, LinearAlgebra, Serialization
@assert VERSION == v"1.13.5" && Threads.nthreads() == 1 && BLAS.get_num_threads() == 1
@assert startswith(pathof(HybridPlasmaPIC), pwd())
println("private post-patch H ", pathof(HybridPlasmaPIC));
flush(stdout);
module Physical
empty!(ARGS)
append!(ARGS, ["read", "d4c"])
include("alt.jl")
@testset "A185 55.5 MHz current" begin
    run("write", "new")
    run("read", "new")
end
end
module Rescan
empty!(ARGS)
push!(ARGS, "fixed")
include("validgap.jl")
end
