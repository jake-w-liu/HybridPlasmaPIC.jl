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
    # Even and odd orders (p ≥ 1 is admissible): odd p flips the sign of the first
    # odd moment and the parity of the alternating drift layout; p = 8 is the top order.
    for p in (2, 3, 8)
        m, mc = Family(; p), Family(; p, alpha = 0)
        for i = 0:2p, j = 0:(2p-i), k = 0:(2p-i-j)
            @test isapprox(
                W.tensor_moment(m, i, j, k),
                W.tensor_moment(mc, i, j, k);
                atol = 2e-9,
                rtol = 2e-14,
            )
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

@testset "tps_surfacewaves: signed reflection and bulk splitting" begin
    W, Family = TPSSurfaceWaves, TPSSurface.MatchedFamily
    f, c = Family(), Family(alpha = 0)
    grid = [0.75, 0.8, 0.85]
    k = 0.1
    l = W.reflection_spectrum(f, k, grid)
    @test l ≈ W.reflection_spectrum(Family(alpha = -1), -k, grid)
    @test l != W.reflection_spectrum(f, -k, grid)
    p = W.spectral_peak(f, k)
    @test W.reflection_spectrum(f, k, [p.lo, p.frequency, p.hi]) ≈ p.height .* [0.5, 1.0, 0.5]
    @test_throws ArgumentError W.reflection_spectrum(f, k, Float64[])
    @test_throws ArgumentError W.reflection_spectrum(f, k, grid; eta = -1e-9)
    q = 0.008 / sqrt(2.0)
    split = real(W.longitudinal_pole(f, q, q).omega - W.longitudinal_pole(f, q, -q).omega)
    M5 = sum(binomial(5, i) * W.tensor_moment(f, i, 5 - i, 0) for i = 0:5) / sqrt(2.0)^5
    @test split ≈ 6M5 * 0.008^5 rtol = 0.005
    @test W.longitudinal_pole(c, q, -q).omega ≈ W.longitudinal_pole(c, q, q).omega
    @test_throws ArgumentError W.longitudinal_pole(f, 0, 0)
end

@testset "tps_surfacewaves: finite pulse series product" begin
    W = TPSSurfaceWaves
    for n in (1, 5)
        a = ComplexF64[complex(i, n - i) for i = 1:n]
        b = reverse(a)
        exact = [sum(a[j] * b[i+1-j] for j = 1:i) for i = 1:n]
        @test W._series_product(a, b) ≈ exact
    end
    @test_throws DimensionMismatch W._series_product(ComplexF64[1, 2], ComplexF64[3])
    @test_throws ArgumentError W._series_product(ComplexF64[], ComplexF64[])
end

@testset "tps_surfacewaves: causal convolution against direct trapezoidal stepping" begin
    E, W = TPSSurface, TPSSurfaceWaves
    f = E.MatchedFamily(p = 3, alpha = -0.4)
    dt = 0.125
    k = -0.18
    nq = 18
    p = W.causal_pulse(f, k; dt, tmax = 12, nq, carrier = 0.79, width = 1.25)
    rule = E._rule(nq)
    q = abs(k) .* tanpi.(rule.x ./ 2)
    n = length(p.t)
    R = [
        sum(
            w * t * exp(1im * k * u * t - 0.5 * ((qi * sx)^2 + k^2 * (1 - f.U^2)) * t^2) for
            (w, u, sx) in E._populations(f)
        ) for qi in q, t in p.t
    ]
    phi = zeros(ComplexF64, nq, n)
    expected = zeros(ComplexF64, n)
    expected[1] = p.drive[1] / 2
    phi[:, 1] .= expected[1]
    for i = 2:n
        hist = [
            dt * (sum(R[j, i-l+1] * phi[j, l] for l = 1:i-1) - R[j, i] * phi[j, 1] / 2) for j = 1:nq
        ]
        expected[i] = (p.drive[i] + sum(hist .* rule.w)) / 2
        phi[:, i] .= expected[i] .- hist
    end
    @test maximum(abs, expected - p.signal) < 1e-12
    @test_throws ArgumentError W.causal_pulse(f, 0.0)
    @test_throws ArgumentError W.causal_pulse(f, k; tmax = 1.04, dt = 0.1)
    t = 0.0:0.1:5.0
    signal = (2 + 1im) .* exp.((0.4im - 0.03) .* t)
    fit = W.decay_fit(t, signal, 0.1, 4.0)
    @test fit.frequency ≈ 0.4 && fit.damping ≈ 0.03 && fit.relative_fit_error < 1e-13
    @test_throws ArgumentError W.decay_fit(t, zero.(signal), 0.0, 4.0)
end
