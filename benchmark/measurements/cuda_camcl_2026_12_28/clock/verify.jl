using Test, HybridPlasmaPIC
import CUDA
const Ext146 = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
@show VERSION pathof(HybridPlasmaPIC) Base.pkgversion(CUDA)
@testset "represented previous substep and changed count" begin
    for T in (Float32, Float64)
        for t in (prevfloat(4floatmin(T)), T(1 / 32), T(2.3), prevfloat(one(T)), floatmax(T)),
            nb in (2, 3, 5, 6, 7, 257, 2^24 + 3, 2^53 + 3, typemax(Int))

            sub = t / nb
            sub / 2 >= floatmin(T) || continue
            receipt = (; bootstrap = :persistent, sub_dt = sub, subcycles = 2)
            @test Ext146._cc_opening_clock(t, 2, receipt)
            @test Ext146._cc_opening_clock(t + prevfloat(4floatmin(T)), 3, receipt)
        end
        x = T(1 / 32)
        receipt = (; bootstrap = :persistent, sub_dt = x, subcycles = 4)
        @test !Ext146._cc_opening_clock(prevfloat(2x), 2, receipt)
        @test !Ext146._cc_opening_clock(prevfloat(2x), 3, receipt)
        @test !Ext146._cc_opening_clock(T(3.25) * x, 2, receipt)
        @test Ext146._cc_opening_clock(T(3.25) * x, 3, receipt)
        @test Ext146._cc_opening_clock(T(2) * x, 3, receipt)
        @test Ext146._cc_opening_clock(T(4) * x, 2, receipt)
    end
end
flush(stdout)
for f in ("cuda_camcl_limits", "cuda_camcl_mixed")
    @testset "$f" begin
        Base.include(Module(gensym()), joinpath(pwd(), "test", "device", f * ".jl"))
    end
    flush(stdout)
end
include("verified_probe.jl")
