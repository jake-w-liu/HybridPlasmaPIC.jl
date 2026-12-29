using Test
include("waterbag.jl")
include("observe.jl")
@testset "host-only geometry and metric checks at largest sizes" begin
    for T in (Float32, Float64), D = 1:3, m in (16, 32)
        metrics = WarmMeasurement.layout(T, Val(D), m, 12)
        println((; T, D, m, metrics...))
    end
end
