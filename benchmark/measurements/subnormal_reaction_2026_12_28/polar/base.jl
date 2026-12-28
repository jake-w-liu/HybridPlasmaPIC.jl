using Test, HybridPlasmaPIC, Random, LinearAlgebra, FFTW
const H = HybridPlasmaPIC
FFTW.set_num_threads(1)
@show VERSION Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads() pathof(H)
@assert VERSION == v"1.13.5" &&
        Threads.nthreads() == BLAS.get_num_threads() == FFTW.get_num_threads() == 1
@assert startswith(pathof(H), pwd())
@assert !haskey(ENV, "PMI_RANK")
mid = joinpath(pwd(), "benchmark", "measurements", "subnormal_reaction_2026_12_28", "midpoint")
include(joinpath(mid, "moments.jl"))
include(joinpath(mid, "stress.jl"))
@show Sys.maxrss()
