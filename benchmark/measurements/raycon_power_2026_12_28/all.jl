using HybridPlasmaPIC, Test, Serialization, LinearAlgebra
const ROOT = pwd()
const TESTS = [
    "models/toroidal_annulus_ion_rf.jl",
    "models/toroidal_annulus_hybrid_restart.jl",
    "models/toroidal_annulus_hybrid_wall_restart.jl",
    "electrons/annulus_rf_heating.jl",
    "raycon",
]
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() BLAS.get_num_threads()
empty!(ARGS);
append!(ARGS, TESTS);
include(joinpath(ROOT, "test/runtests.jl"))
module Pending
include(joinpath(@__DIR__, "pending.jl"))
end
module Damping
include(joinpath(@__DIR__, "ampl.jl"))
end
GC.gc()
module History
empty!(ARGS)
append!(ARGS, ["read", "../old"])
include(joinpath(@__DIR__, "historical.jl"))
end
GC.gc()
module Mixture
include(joinpath(@__DIR__, "mixed.jl"))
end
