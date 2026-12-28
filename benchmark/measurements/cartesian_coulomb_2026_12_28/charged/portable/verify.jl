using Test
import CUDA
import HybridPlasmaPIC
println((;
    VERSION,
    cuda = pkgversion(CUDA),
    gpu = CUDA.name(CUDA.device()),
    path = pathof(HybridPlasmaPIC),
    threads = Threads.nthreads(),
))
flush(stdout)
root = pwd()
for path in (
    "test/device/cuda_cartesian_coulomb.jl",
    "test/device/cuda_collision_statistics.jl",
    "test/device/cuda_electrostatic.jl",
    "benchmark/measurements/cartesian_coulomb_2026_12_28/occupancy.jl",
)
    mod = Core.eval(Main, :(module $(gensym()) end))
    @testset "$path" begin
        Base.include(mod, joinpath(root, path))
    end
    flush(stdout)
    GC.gc()
end
