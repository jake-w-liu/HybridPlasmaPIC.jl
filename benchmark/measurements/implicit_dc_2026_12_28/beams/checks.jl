using Test, HybridPlasmaPIC
include(joinpath(pwd(), "test", "support", "TestSupport.jl"))
for name in ("onepair", "boundsaudit", "proj37", "edge3175", "lattice7")
    sandbox = @eval Main module $(Symbol("check_", name)) end
    @testset "$name" begin
        Base.include(sandbox, joinpath(@__DIR__, name * ".jl"))
    end
end
