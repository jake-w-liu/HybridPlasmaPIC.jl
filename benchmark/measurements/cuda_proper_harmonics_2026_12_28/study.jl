include("analytic.jl")
@testset "Independent direct Fourier control" begin
    global models = controls()
end
include("device.jl")
@testset "Direct harmonic versus actual GPU" begin
    validate_finite(models)
end
@testset "Translated symbol versus actual GPU" begin
    validate_tangent()
end
@testset "Sampling noise on actual GPU" begin
    noise()
end
