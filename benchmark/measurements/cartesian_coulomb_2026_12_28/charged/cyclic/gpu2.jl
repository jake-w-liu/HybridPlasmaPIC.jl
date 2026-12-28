using Test
using LinearAlgebra
BLAS.set_num_threads(1)
import CUDA
CUDA.allowscalar(false)
import HybridPlasmaPIC
println((;
    VERSION,
    project = Base.active_project(),
    julia_threads = Threads.nthreads(),
    blas = BLAS.get_num_threads(),
    package = pathof(HybridPlasmaPIC),
    cuda = pkgversion(CUDA),
    gpu = CUDA.name(CUDA.device()),
))
flush(stdout)
@testset "P14 focused verification" begin
    for path in (
        "test/device/cuda_cartesian_coulomb.jl",
        "benchmark/measurements/cartesian_coulomb_2026_12_28/charged/reuse_angles.jl",
        "benchmark/measurements/cartesian_coulomb_2026_12_28/charged/transport.jl",
    )
        scope = Core.eval(Main, :(module $(gensym()) end))
        @testset "$path" begin
            Base.include(scope, joinpath(pwd(), path))
        end
        println((; path, complete = true))
        flush(stdout)
        GC.gc()
    end
end
