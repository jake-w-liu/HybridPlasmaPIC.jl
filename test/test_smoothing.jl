# Tests for the explicit binomial (1,2,1)/4 smoothing operator.
# Oracle: a pure cosine mode cos(k x_g) on a periodic grid is an exact
# eigenfunction of the stencil with eigenvalue cos²(k dx/2) per pass per axis.
# The oracle (smoothing_transfer) is closed-form and independent of the
# in-place stencil implementation under test. Both are generic in the float type.

using HybridPlasmaPIC, Test, LinearAlgebra, Random

@testset "smoothing_transfer analytic form" begin
    dx = 0.1
    for k in (0.0, 1.3, 3.7)
        @test smoothing_transfer(k, dx; passes = 1) ≈ cos(k * dx / 2)^2
        for p in (0, 2, 5)                       # passes compose multiplicatively
            @test smoothing_transfer(k, dx; passes = p) ≈ smoothing_transfer(k, dx; passes = 1)^p
        end
    end
    @test smoothing_transfer(0.0, dx; passes = 3) == 1.0          # k=0 preserved exactly
    @test smoothing_transfer(π / dx, dx; passes = 1) ≈ 0.0 atol = 1e-12   # Nyquist removed
    @test smoothing_transfer(2.0, dx; passes = 0) == 1.0          # passes = 0 is identity
    @test_throws ArgumentError smoothing_transfer(1.0, dx; passes = -1)
    # The filter never amplifies: transfer in [0, 1] over every resolved mode.
    @test all(m -> 0 <= smoothing_transfer(Float64(m), 2π / 40; passes = 1) <= 1, 0:20)
end

@testset "1-D single mode multiplied by transfer to ~1e-12" begin
    g = FourierGrid((32,), (2π,))
    dx = g.dx[1]
    xg = [(i - 1) * dx for i = 1:32]
    for mode in (2, 7), passes in (1, 3)  # L = 2π ⇒ k = integer mode number
        f = cos.(mode .* xg)
        f0 = copy(f)
        binomial_smooth!(f, g; passes = passes)
        @test maximum(abs.(f .- smoothing_transfer(mode, dx; passes = passes) .* f0)) < 1e-12
        @test binomial_smooth!(copy(f0), g, BinomialSmoothWorkspace(g); passes) == f
    end
end

@testset "k=0 uniform field unchanged & total conserved" begin
    for n in ((24,), (16, 20), (8, 10, 12))
        g = FourierGrid(n, ntuple(_ -> 2π, length(n)))
        f = fill(2.5, n...)
        binomial_smooth!(f, g; passes = 3)
        @test all(==(2.5), f)                   # uniform field exactly unchanged
        # total (k=0 content) conserved for an arbitrary field too
        Random.seed!(7)
        h = randn(n...)
        s_before = sum(h)
        binomial_smooth!(h, g; passes = 2)
        @test isapprox(sum(h), s_before; rtol = 1e-12)
    end
end

@testset "multi-D separable transfer (product over axes)" begin
    n = (16, 24)
    g = FourierGrid(n, (2π, 2π))
    kx, ky = 3.0, 5.0
    f = [cos(kx * (i - 1) * g.dx[1]) * cos(ky * (j - 1) * g.dx[2]) for i = 1:n[1], j = 1:n[2]]
    f0 = copy(f)
    binomial_smooth!(f, g; passes = 2)
    factor = prod(smoothing_transfer(k, g.dx[d]; passes = 2) for (d, k) in ((1, kx), (2, ky)))
    @test maximum(abs.(f .- factor .* f0)) < 1e-12
end

@testset "passes = 0 is identity; argument checking; no amplification" begin
    g = FourierGrid((16, 16), (2π, 2π))
    f = randn(16, 16)
    f0 = copy(f)
    @test binomial_smooth!(f, g; passes = 0) === f
    @test f == f0
    @test_throws ArgumentError binomial_smooth!(f, g; passes = -1)
    @test_throws DimensionMismatch binomial_smooth!(randn(8, 8), g; passes = 1)

    g1 = FourierGrid((40,), (2π,))
    Random.seed!(11)
    f = randn(40)
    e_before = norm(f)
    binomial_smooth!(f, g1; passes = 1)
    @test norm(f) <= e_before + 1e-12
end
