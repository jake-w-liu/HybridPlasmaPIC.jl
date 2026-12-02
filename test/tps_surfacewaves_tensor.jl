using Test, LinearAlgebra
using HybridPlasmaPIC: TPSSurface, TPSSurfaceWaves

@testset "tps_surfacewaves: full Maxwell tensor from direct velocity-space integral" begin
    W, E = TPSSurfaceWaves, TPSSurface
    # Brute-force causal Gaussian quadrature in laboratory axes. No fitted
    # functions, projected velocity moments, or plasma dispersion function.
    f = E.MatchedFamily(U = 0.42, d = 0.58, alpha = -0.36)
    n = 20
    H = eigen(SymTridiagonal(zeros(n), sqrt.(1.0:n-1)))
    nodes = H.values
    w = H.vectors[1, :] .^ 2
    K = 0.2
    theta = 0.72
    om = 0.2 + 0.9im
    c = 2.7
    mu = 0.013
    tr = 0.31
    a, b = sincos(theta)
    nvec = [a, b, 0.0]
    R = [a b 0.0; b -a 0.0; 0.0 0.0 1.0]
    eye = Matrix{Float64}(I, 3, 3)
    mass = [(h, u, sx, sqrt(1 - f.U^2)) for (h, u, sx) in E._populations(f)]
    push!(mass, (mu, 0.0, sqrt(mu * tr), sqrt(mu * tr)))
    tensor = complex.((om^2 - 1 - mu) * eye + (c * K)^2 * (nvec * nvec' - eye))
    for (weight, u, sx, sy) in mass, i = 1:n, j = 1:n, l = 1:n
        v = (nodes[i] * sx, u + nodes[j] * sy, nodes[l] * sx)
        den = om - K * (a * v[1] + b * v[2])
        h = weight * w[i] * w[j] * w[l]
        for y = 1:3, x = 1:3
            tensor[x, y] -=
                h * (K * (nvec[x] * v[y] + v[x] * nvec[y]) / den + K^2 * v[x] * v[y] / den^2)
        end
    end
    B = W.maxwell_tensor(f, K, theta, om; c, mu, Ti_Te = tr)
    @test maximum(abs, B - R' * tensor * R) < 5e-10
    @test abs(B[1, 2]) > 1e-4 && B == transpose(B)
    m = W.bulk_modes(f, K, theta, om; c, mu, Ti_Te = tr)
    @test m.ordinary ≈ B[3, 3]
    @test m.hybrid ≈ (K / om)^2 * det(B[1:2, 1:2])
    @test_throws ArgumentError W.maxwell_tensor(f, K, NaN, om)
    @test_throws ArgumentError W.maxwell_tensor(f, 0.0, theta, om)
    @test_throws ArgumentError W.maxwell_tensor(f, 1e-200, theta, om) # K² scale underflows
end

@testset "tps_surfacewaves: retardation, mobile ions, instability signs and controls" begin
    W, E = TPSSurfaceWaves, TPSSurface
    f = E.MatchedFamily()
    pole = W.maxwell_surface_pole(f, 0.03)
    electrostatic = E.surface_pole(f, 0.03).omega
    @test abs(pole.omega - electrostatic) > 1e-5
    @test abs(W.maxwell_surface_pole(f, 0.03; c = 2000.0).omega - electrostatic) <
          0.1abs(pole.omega - electrostatic)
    @test W.maxwell_surface_pole(E.MatchedFamily(alpha = -1), -0.03).omega ≈ pole.omega
    @test W.mobile_ion_surface_pole(f, 0.03; mu = 0).omega ≈ electrostatic
    @test abs(W.mobile_ion_surface_pole(f, 0.03).omega - electrostatic) > 1e-7
    @test_throws ArgumentError W.maxwell_surface_pole(f, 0.0)
    K = 0.0015
    theta = π / 2
    d = W.detected_branch(f, K, theta)
    z = only(d.roots).omega
    @test round(Int, d.count.hybrid) == 1 && round(Int, d.count.ordinary) == 0 && imag(z) > 0
    @test abs(W.bulk_modes(f, K, theta, z; nt = 96).hybrid) < 1e-10
    @test W.bulk_contour(f, 0.03, theta).hybrid ≈ 0 atol = 1e-10
    @test W.bulk_contour(f, K, theta; eta = 2e-7, dense = true).hybrid ≈ 1 atol = 1e-10
    cut = W.perpendicular_cutoff(f)
    @test abs(W.bulk_modes(f, cut.K, theta, 0).hybrid) < 1e-10 && cut.K > K
    p = W.penrose_minima(f, π / 3)
    dense = W.penrose_minima(f, π / 3; dense = true)
    @test !isempty(p) && all(r -> r.P < 0, p)
    @test [r.v for r in p] ≈ [r.v for r in dense]
    @test isempty(W.penrose_minima(f, π / 2))
end
