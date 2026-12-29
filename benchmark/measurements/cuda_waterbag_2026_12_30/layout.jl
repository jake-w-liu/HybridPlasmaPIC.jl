using Test
include("waterbag.jl")
include("observe.jl")
@testset "host-only geometry and metric checks" begin
    @test Meta.parse(read(joinpath(@__DIR__, "device.jl"), String)) isa Expr
    for T in (Float32, Float64), D = 1:3
        metrics = WarmMeasurement.layout(T, Val(D), 8, 12)
        println((; T, D, metrics...))
    end
end
