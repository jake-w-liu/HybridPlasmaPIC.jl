using HybridPlasmaPIC, LinearAlgebra, FFTW, Test, Serialization, Random
const H = HybridPlasmaPIC
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@assert VERSION == v"1.13.5" &&
        Threads.nthreads() == Threads.nthreads(:default) == 1 &&
        Threads.nthreads(:interactive) == 0
@assert BLAS.get_num_threads() == FFTW.get_num_threads() == 1
@assert realpath(pathof(H)) == realpath(joinpath(pwd(), "src", "HybridPlasmaPIC.jl"))
println(
    "version=",
    VERSION,
    " threads=",
    Threads.nthreads(),
    " BLAS=",
    BLAS.get_num_threads(),
    " FFTW=",
    FFTW.get_num_threads(),
    " path=",
    pathof(H),
    " project=",
    Base.active_project(),
)
flush(stdout)
