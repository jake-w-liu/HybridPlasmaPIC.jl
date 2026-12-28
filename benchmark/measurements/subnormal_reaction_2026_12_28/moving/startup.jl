using LinearAlgebra, FFTW, HybridPlasmaPIC
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@assert VERSION == v"1.13.5"
@assert Threads.nthreads() == 1
@assert startswith(pathof(HybridPlasmaPIC), pwd())
@show pathof(HybridPlasmaPIC) VERSION BLAS.get_num_threads() FFTW.get_num_threads()
