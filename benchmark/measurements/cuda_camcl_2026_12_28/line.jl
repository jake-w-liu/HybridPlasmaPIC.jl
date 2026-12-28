using Test, CUDA, HybridPlasmaPIC
@show VERSION Base.pkgversion(CUDA) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC)
@testset "D1 CAM-CL admission and output" begin
    for script in ("cuda_camcl_mixed", "cuda_camcl_limits")
        mod = @eval Main module $(gensym(:Probe)) end
        Base.include(mod, joinpath(pwd(), "test/device", script * ".jl"))
    end
end
