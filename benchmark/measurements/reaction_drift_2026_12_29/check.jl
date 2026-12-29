using HybridPlasmaPIC, LinearAlgebra, FFTW
@assert VERSION in (v"1.13.5", v"1.13.6")
@assert realpath(pkgdir(HybridPlasmaPIC)) == realpath(pwd())
@assert BLAS.get_num_threads() == 1
FFTW.set_num_threads(1)
@show VERSION pkgdir(HybridPlasmaPIC) Sys.CPU_NAME Threads.nthreads()
@show BLAS.get_num_threads() FFTW.get_num_threads()
@show pkgversion(FFTW) pkgversion(HybridPlasmaPIC.SpectralOperators)
flush(stdout)
include(abspath(popfirst!(ARGS)))
@show Sys.maxrss()
