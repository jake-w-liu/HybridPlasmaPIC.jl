using HybridPlasmaPIC
import MPI
@assert !MPI.Initialized()
include("wavegpu.jl")
module PackageTests
using HybridPlasmaPIC
const ARGS = ["device/cuda_implicit_em", "device/cuda_spectral_maxwell"]
include(joinpath(pkgdir(HybridPlasmaPIC), "test", "runtests.jl"))
end
