using Test, HybridPlasmaPIC, CUDA
@assert CUDA.functional() && CUDA.cuFFT.functional()
@show VERSION Base.pkgversion(CUDA) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC)
@testset "Ordered Cartesian endpoint sources" begin
    for file in (
        "cuda_cartesian_bath_coulomb",
        "cuda_cartesian_coulomb",
        "cuda_electrostatic_cartesian_bath",
        "cuda_electrostatic",
    )
        @show file
        flush(stdout)
        @testset "$file" begin
            mod = @eval Main module $(gensym(:C)) end
            Base.include(mod, joinpath(pwd(), "test", "device", file * ".jl"))
        end
        GC.gc(true)
        CUDA.reclaim()
    end
end
