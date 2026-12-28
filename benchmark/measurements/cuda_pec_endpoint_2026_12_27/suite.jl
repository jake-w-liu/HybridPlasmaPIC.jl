using HybridPlasmaPIC, LinearAlgebra, Test
import CUDA, MPI
CUDA.allowscalar(false)
@assert CUDA.functional() &&
        !MPI.Initialized() &&
        Threads.nthreads() == 1 &&
        BLAS.get_num_threads() == 1
println((VERSION, pathof(HybridPlasmaPIC), Base.pkgversion(CUDA), CUDA.name(CUDA.device())))
@assert normpath(dirname(dirname(pathof(HybridPlasmaPIC)))) == normpath(pwd())
@testset "PEC suite" begin
    for file in ("cuda_pec_boris", "cuda_pec_midpoint", "cuda_pec_origin")
        println("Running ", file)
        flush(stdout)
        @testset "$file" begin
            m = Module()
            Base.eval(m, :(include(path) = Base.include(@__MODULE__, path)))
            root = pwd()
            Base.include(m, joinpath(root, "test", "device", file * ".jl"))
        end
        flush(stdout)
    end
end
