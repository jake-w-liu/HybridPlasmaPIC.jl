using HybridPlasmaPIC, LinearAlgebra, FFTW, Random, Test
const H = HybridPlasmaPIC
FFTW.set_num_threads(1)
@show VERSION Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads() pathof(H)
@assert VERSION == v"1.13.5" && Threads.nthreads() == BLAS.get_num_threads() == 1
@assert FFTW.get_num_threads() == 1
