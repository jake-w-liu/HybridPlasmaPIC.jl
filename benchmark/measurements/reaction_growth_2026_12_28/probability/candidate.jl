using HybridPlasmaPIC, LinearAlgebra
@assert VERSION == v"1.13.5" && startswith(pathof(HybridPlasmaPIC), pwd())
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() BLAS.get_num_threads()
const before = popfirst!(ARGS)
const after = ARGS[2]
include(joinpath(pwd(), "benchmark/ionizing_electrostatic.jl"))
for name in NAMES
    for suffix in ("", ".next", ".diagnostics")
        @assert same(
            deserialize(joinpath(before, string(name) * suffix)),
            deserialize(joinpath(after, string(name) * suffix)),
        )
    end
    replay(name, before)
    flush(stdout)
end
@show Sys.maxrss()
