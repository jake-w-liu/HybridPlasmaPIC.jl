using HybridPlasmaPIC
println("Julia ", VERSION, " ", pathof(HybridPlasmaPIC))
@assert VERSION == v"1.13.5"
@assert realpath(pathof(HybridPlasmaPIC)) ==
        realpath(joinpath(@__DIR__, "src", "src", "HybridPlasmaPIC.jl"))
@assert Threads.nthreads() == 1
