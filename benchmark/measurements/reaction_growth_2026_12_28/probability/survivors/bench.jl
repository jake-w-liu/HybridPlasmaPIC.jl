using HybridPlasmaPIC, FFTW, LinearAlgebra
@assert Threads.nthreads() == 1 && BLAS.get_num_threads() == 1
@assert VERSION == v"1.13.5" && startswith(pathof(HybridPlasmaPIC), pwd())
FFTW.set_num_threads(1)
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads()
include(joinpath(pwd(), "benchmark/ionizing_electrostatic.jl"))
@show Sys.maxrss()
