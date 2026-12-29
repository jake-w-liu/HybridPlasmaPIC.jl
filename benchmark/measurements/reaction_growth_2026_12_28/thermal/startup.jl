using LinearAlgebra, FFTW
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@assert VERSION == v"1.13.5" && Threads.nthreads() == 1 && BLAS.get_num_threads() == 1
using HybridPlasmaPIC, Random, Test, Serialization
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
@show VERSION Sys.CPU_NAME Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads() pathof(
    H,
)
@assert startswith(realpath(pathof(H)), realpath(joinpath(pwd(), "src")))
flush(stdout)
