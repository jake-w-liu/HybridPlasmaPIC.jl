using LinearAlgebra, FFTW, HybridPlasmaPIC
FFTW.set_num_threads(1)
@show VERSION Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads() pathof(
    HybridPlasmaPIC,
)
@assert VERSION == v"1.13.5" &&
        Threads.nthreads() == BLAS.get_num_threads() == FFTW.get_num_threads() == 1
@assert startswith(pathof(HybridPlasmaPIC), pwd())
@assert !haskey(ENV, "PMI_RANK")
include(joinpath(pwd(), "test/runtests.jl"))
@show Sys.maxrss()
