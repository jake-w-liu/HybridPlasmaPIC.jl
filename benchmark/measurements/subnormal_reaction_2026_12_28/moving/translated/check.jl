using HybridPlasmaPIC, LinearAlgebra, FFTW, Random, Test, Serialization, SHA
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@assert VERSION == v"1.13.5" && Threads.nthreads() == 1
@assert startswith(pathof(H), pwd())
@show pathof(H) VERSION BLAS.get_num_threads() FFTW.get_num_threads()
