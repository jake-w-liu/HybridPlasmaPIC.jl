using FFTW, HybridPlasmaPIC, LinearAlgebra
@assert VERSION == v"1.13.5"
@assert startswith(pathof(HybridPlasmaPIC), pwd())
FFTW.set_num_threads(1)
@show pathof(HybridPlasmaPIC) Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads()
include(joinpath(pwd(), "validation/49_reaction_statistics/run.jl"))
results = case_49_reaction_statistics(joinpath(@__DIR__, "case49"))
@show length(results) count(x -> x.status == "pass", results) Sys.maxrss()
@assert length(results) == 64 && all(x -> x.status == "pass", results)
