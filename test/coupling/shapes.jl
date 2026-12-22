# Weights of the particle shapes at the ends of their pieces.
using HybridPlasmaPIC, Test, Main.TestSupport
include("support/shares.jl")

@testset "The weights of a shape are its shares in $T" for T in (Float32, Float64)
    # Whole and half cells with their neighbors, and the last numbers that have fractions.
    ends = T[0, 1/2, 1, 3/2, 2, 5/2, 2^21, 2^21+1/2]
    places = [ends; nextfloat.(ends); prevfloat.(ends[2:end])]
    for shape in (NGP(), CIC(), TSC(), PCS()), s in places
        base, weights = H._stencil1d(shape, s)
        @test length(weights) == H.width(shape)
        exact = [Q(share(shape, base + k - 1 - Q(s))) for k in eachindex(weights)]
        @test sum(exact) == 1
        @test maximum(abs, Q.(weights) .- exact) <= eps(T)
    end
end

@testset "The mean of the quadratic weights along a straight path" begin
    # The particle moves from 0.3 before to 0.2 behind its node. Simpson's rule is exact here.
    weights(d) = [(1 / 2 - d)^2 / 2, 3 / 4 - d^2, (1 / 2 + d)^2 / 2]
    path(d) = (1 / 2 - d, 1 / 2 + d)
    average = H._tsc_chart_average(path(-0.3), path(0.2), H._DefaultScalarOps())
    simpson = (weights(-0.3) + 4 * weights(-0.05) + weights(0.2)) / 6
    @test maximum(abs, average .- simpson) <= 4eps()
end

@testset "A cloud keeps its width in its own precision" begin
    @test YeeTriangularCloud(0.1f0).half_width === 0.1f0
    message = "half-width must be finite and positive"
    check_inputs(map(a -> message => () -> YeeTriangularCloud(a), (0.0, -1.0f0, Inf, NaN))...)
end
