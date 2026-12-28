using Test, HybridPlasmaPIC, CUDA
@assert CUDA.functional()
@show VERSION Base.pkgversion(CUDA) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC)
include(joinpath(pwd(), "test/support/TestSupport.jl"))
@testset "Coulomb history, host checks and resident execution" begin
    for name in ("cuda_host", "cuda_cartesian_coulomb", "cuda_cartesian_bath_coulomb")
        mod = @eval Main module $(gensym(:Case)) end
        Base.include(mod, joinpath(pwd(), "test", "device", name * ".jl"))
    end
end
