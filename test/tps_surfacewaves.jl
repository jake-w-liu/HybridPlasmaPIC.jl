using Test
using HybridPlasmaPIC: TPSSurface, TPSSurfaceWaves

@testset "tps_surfacewaves: distributions and matched hierarchy" begin
    W, Family = TPSSurfaceWaves, TPSSurface.MatchedFamily
    f, c, r = Family(), Family(alpha = 0), Family(alpha = -1)
    x, y = [-1.0, 0.0, 0.25], [-0.3, 1.25]
    a, b, d = [W.velocity_distribution(m, x, y) for m in (f, c, r)]
    @test size(a.joint) == (3, 2)
    @test a.normal ≈ b.normal && a.parallel ≈ b.parallel
    @test b.joint ≈ b.normal * transpose(b.parallel)
    @test a.joint != b.joint && all(>(0), a.joint)
    @test a.joint ≈ W.velocity_distribution(r, x, -y).joint
    @test a.current ≈ -d.current && maximum(abs, b.current) < 1e-15
    @test_throws ArgumentError W.velocity_distribution(f, [NaN], y)
    @test_throws ArgumentError W.tensor_moment(f, 1, -1, 0)
    for p in 2:8
        m, mc = Family(; p), Family(; p, alpha = 0)
        for i in 0:2p, j in 0:(2p-i), k in 0:(2p-i-j)
            @test isapprox(W.tensor_moment(m, i, j, k), W.tensor_moment(mc, i, j, k); atol = 2e-9, rtol = 2e-14)
        end
        first_odd = m.U * (-1)^p * factorial(2p) * (m.d / (2p))^p
        @test W.tensor_moment(m, 2p, 1, 0) ≈ first_odd rtol = 2e-8
    end
    coeff = W.surface_coefficients(f)
    control, reverse = W.surface_coefficients(c), W.surface_coefficients(r)
    @test coeff.A0 ≈ control.A0
    @test abs(control.A1) < 1e-12 && reverse.A1 ≈ -coeff.A1
    @test imag(coeff.A1) > 0 && imag(coeff.A0) > 0
    @test imag(W.surface_coefficients(f; omega = -1im).A1) < 0
    @test_throws ArgumentError W.surface_coefficients(f; omega = 1)
    @test_throws ErrorException W.surface_coefficients(f; nq = 3)
end
