using Test
mkpath(joinpath(@__DIR__, "logs"))
@testset "Moving ionization targets" begin
    include("baseline-extras.jl")
    module_checks = (
        "transaction.jl",
        get(ENV, "AUDIT_EXPECT_FIXED", "") == "1" ? "axial-verify.jl" : "axial.jl",
    )
    for file in module_checks
        sandbox = @eval Main module $(gensym(:Control)) end
        @testset "$file" begin
            Base.include(sandbox, joinpath(@__DIR__, file))
        end
    end
end
