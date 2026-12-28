include("harmonics.jl")
using HybridPlasmaPIC
import CUDA
@assert VERSION == v"1.13.5" && BLAS.get_num_threads() == Threads.nthreads() == 1
@assert CUDA.functional() && CUDA.cuFFT.functional()
@assert normpath(pathof(HybridPlasmaPIC)) ==
        normpath(joinpath(@__DIR__, "..", "..", "..", "src", "HybridPlasmaPIC.jl"))
CUDA.allowscalar(false)
println(
    "BACKEND ",
    (;
        version = VERSION,
        cuda = pkgversion(CUDA),
        device = CUDA.name(CUDA.device()),
        source = pathof(HybridPlasmaPIC),
        blas = BLAS.get_num_threads(),
        threads = Threads.nthreads(),
    ),
)
flush(stdout)
module FineGrid
const ARGS = ["--fine"]
include("../../../benchmark/measurements/cuda_cartesian_proper_2026_12_27/waves.jl")
end
flush(stdout)
module Stratified
include("../../../benchmark/measurements/cuda_cartesian_turns_2026_12_27/stratified.jl")
end
flush(stdout)
module DirectDevice
using Test
@testset "Cartesian hardware suite" begin
    include("../../../test/device/cuda_electrostatic_cartesian.jl")
end
end
flush(stdout)
# Keep the baseline failure visible to the caller, and preserve the exit status.
module Original
include("../../../benchmark/measurements/cuda_cartesian_proper_2026_12_27/waves.jl")
end
