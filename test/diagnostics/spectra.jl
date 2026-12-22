# Power spectrum of a periodic field along the first axis.
using HybridPlasmaPIC, Test, Main.TestSupport

@testset "The power spectrum adds the power of both directions and all transverse modes" begin
    # On an 8 x 3 grid a uniform value a gives |24a|^2, and so does a at the highest
    # frequency. A cosine puts half of its amplitude into each of its modes: two for a wave
    # along x and four for a product of waves along x and y.
    g = FourierGrid((8, 3), (4.0, 1.0))
    field = [
        2 + 3 * cospi(i / 2) + (-1)^i / 2 + cospi(i / 4) * cospi(2j / 3) for i = 0:7, j = 0:2
    ]
    k, power = power_spectrum(field, g)
    @test k ≈ pi / 2 .* (0:4) rtol = 4eps()
    @test power ≈ [48^2, 4 * 6^2, 2 * 36^2, 0, 12^2] rtol = 64eps()
    # An odd grid has no unpaired highest mode.
    k, power = power_spectrum([cospi(4i / 5) for i = 0:4, j = 1:1], FourierGrid((5, 1), (1.0, 1.0)))
    @test k ≈ 2pi .* (0:2) rtol = 4eps()
    @test power ≈ [0, 0, 2 * 2.5^2] rtol = 64eps()
    check_inputs(
        "field size (3, 8) does not match grid size (8, 3)" => () -> power_spectrum(ones(3, 8), g),
        "does not match grid eltype" => () -> power_spectrum(ones(Float32, 8, 3), g),
    )
end
