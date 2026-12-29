using HybridPlasmaPIC, FFTW, LinearAlgebra
@assert Threads.nthreads() == BLAS.get_num_threads() == FFTW.get_num_threads() == 1
const root = only(ARGS)
const charged = joinpath(pwd(), "benchmark/measurements/charged_ionization_2026_12_28")
module Wave
ARGS[1] = joinpath(Main.root, "verified")
include(joinpath(Main.charged, "wave.jl"))
end
module Threshold
ARGS[1] = joinpath(Main.root, "nonlinear")
include(joinpath(Main.charged, "threshold.jl"))
end
module Passage
ARGS[1] = joinpath(Main.root, "passage")
include(joinpath(Main.charged, "passage.jl"))
end
