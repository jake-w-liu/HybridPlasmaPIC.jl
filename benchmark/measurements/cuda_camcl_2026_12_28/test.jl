using Test, HybridPlasmaPIC, CUDA, LinearAlgebra
BLAS.set_num_threads(1)
@show VERSION Base.pkgversion(CUDA) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC)
@assert CUDA.functional() && CUDA.cuFFT.functional()
CUDA.allowscalar(false)
include(joinpath(pwd(), "test/support/TestSupport.jl"))
@testset "CAM-CL on CUDA, Cartesian and original" begin
    for (name, args) in (
        ("cuda_camcl_mixed", []),
        ("cuda_camcl_limits", []),
        ("cuda_cartesian_camcl", []),
        ("clock140", []),
        ("case", []),
        ("audit", []),
        ("gate140", ["cartesian"]),
        ("sound140", ["cartesian"]),
        ("gate140", ["legacy"]),
        ("cuda_hybrid", []),
        ("cuda_models", []),
    )
        @testset "$name $args" begin
            @show name args
            flush(stdout)
            mod = @eval Main module $(gensym(:Case)) end
            dir = startswith(name, "cuda_") ? joinpath(pwd(), "test/device") : @__DIR__
            empty!(ARGS)
            append!(ARGS, args)
            Base.include(mod, joinpath(dir, name * ".jl"))
        end
        GC.gc()
        CUDA.reclaim()
    end
end
