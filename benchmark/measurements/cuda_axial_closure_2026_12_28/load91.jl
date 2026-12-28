using HybridPlasmaPIC, Test, Serialization
import CUDA
const K91 = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
const H91 = HybridPlasmaPIC
const HOME91 = @__DIR__
const ROOT91 = joinpath(HOME91, "src91")
@assert VERSION == v"1.13.5" && Threads.nthreads() == 1
@assert pathof(H91) == joinpath(ROOT91, "src", "HybridPlasmaPIC.jl")
@assert K91 !== nothing
println("Path ", pathof(H91), " ", pathof(K91))
@assert CUDA.functional() && CUDA.cuFFT.functional()
CUDA.allowscalar(false)
println(
    "Julia ",
    VERSION,
    " CUDA ",
    pkgversion(CUDA),
    " device ",
    CUDA.name(CUDA.device()),
    " spectral ",
    pkgversion(H91.SpectralOperators),
)
flush(stdout)
include(joinpath(HOME91, ENV["HPIC_DRIVER"] * ".jl"))
