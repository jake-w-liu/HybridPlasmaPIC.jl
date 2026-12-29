using HybridPlasmaPIC, LinearAlgebra, FFTW
@assert realpath(pwd()) == realpath(pkgdir(HybridPlasmaPIC))
@assert VERSION >= v"1.13"
@assert Threads.nthreads() == BLAS.get_num_threads() == 1
FFTW.set_num_threads(1)
@show pathof(HybridPlasmaPIC) VERSION BLAS.get_num_threads() Threads.nthreads()
@assert first(ARGS) in ("before", "after")
module Witness
const ORIGINAL = first(ARGS) == "before"
include("witness.jl")
end
module Stress
include("stress.jl")
end
