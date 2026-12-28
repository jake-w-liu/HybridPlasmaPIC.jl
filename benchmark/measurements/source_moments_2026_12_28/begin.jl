using HybridPlasmaPIC, Random, LinearAlgebra, FFTW, Test
const H = HybridPlasmaPIC
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@assert VERSION >= v"1.13" && Threads.nthreads() == 1 && BLAS.get_num_threads() == 1
println((;
    VERSION,
    package = pathof(H),
    threads = Threads.nthreads(),
    blas = BLAS.get_num_threads(),
    fftw = FFTW.get_num_threads(),
    rss = Sys.maxrss(),
))
flush(stdout)
