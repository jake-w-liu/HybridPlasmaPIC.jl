@testset verbose = true "Paired, sustained and independent qualification" begin
    @testset "Paired" begin
        empty!(ARGS)
        push!(ARGS, "after")
        include("pair.jl")
    end
    @testset "Reflected ballistic pair" begin
        m = Module(:Pressure)
        Core.eval(m, :(include(path) = Base.include($m, path)))
        Base.include(m, joinpath(@__DIR__, "walls.jl"))
    end
    @testset "Extra signed currents" begin
        m = Module(:Stress)
        Core.eval(m, :(include(path) = Base.include($m, path)))
        Base.include(m, joinpath(@__DIR__, "signedextra.jl"))
    end
    @testset "Independent" begin
        include("verify.jl")
    end
end
