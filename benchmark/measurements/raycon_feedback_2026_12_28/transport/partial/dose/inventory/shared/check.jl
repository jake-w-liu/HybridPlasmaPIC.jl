using LinearAlgebra, FFTW
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
using HybridPlasmaPIC
@assert VERSION >= v"1.13.0"
@assert Threads.nthreads() == BLAS.get_num_threads() == FFTW.get_num_threads() == 1
@assert realpath(pathof(HybridPlasmaPIC)) == realpath(joinpath(pwd(), "src", "HybridPlasmaPIC.jl"))
@show VERSION Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads() pathof(
    HybridPlasmaPIC,
) Base.active_project()
flush(stdout)
