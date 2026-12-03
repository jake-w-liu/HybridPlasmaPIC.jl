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

module SurfaceWaveTableContracts
using Test
include(joinpath(@__DIR__, "..", "benchmark", "tps_papers", "surfacewave", "verify_peak.jl"))
module PanelInputs
include(joinpath(@__DIR__, "..", "benchmark", "tps_papers", "surfacewave", "panels.jl"))
end

@testset "TPS surface peak uses all and only counted coordinates" begin
    mesh = broad_mesh()
    ks = collect(mesh.K)
    broad = [
        (;
            angle = a,
            K = k,
            ordinary = 0.0,
            hybrid = Float64(a == 90 && k in ks[6:7]),
            maxstep = 0.07,
            samples = 451,
            min_hybrid = 0.03,
            min_ordinary = 0.01,
        ) for a in mesh.angles for k in ks
    ]
    roots = [
        (angle = 90, K = k, mode = 2, omega_r = 0.0, growth = k / 3, residual = 0.0) for
        k in ks[6:7]
    ]
    peaks = [(; angle = a) for a in (60, 75, 90)]
    @test isnothing(check_screen(reverse(broad), reverse(roots), reverse(peaks)))
    @test_throws "missing counted" check_screen(broad, roots[2:end], peaks)
    @test_throws "duplicate root" check_screen(broad, [roots; roots[1]], peaks)
    @test_throws "broad coordinate" check_screen([broad[2]; broad[2:end]], roots, peaks)
    @test_throws "uncounted" check_screen(broad, [merge(roots[1], (; mode = 1)), roots[2]], peaks)
    @test_throws "unresolved growing" check_screen(
        broad,
        [merge(roots[1], (; growth = 1e-8)), roots[2]],
        peaks,
    )
end

@testset "TPS panel pairs both directions at the same spread" begin
    ks = PanelInputs.principal_tm_mesh()
    data = [
        (U = 0.65, d = 0.9, alpha = 1, c = 400, k = s * k, gamma = 3 + s) for k in ks for
        s in (-1, 1)
    ]
    pairs = PanelInputs.maxwell_ratios(reverse(data))
    @test [p.tm_ratio for p in pairs] == fill(2, length(ks))
    @test_throws "Maxwell coordinates" PanelInputs.maxwell_ratios(
        [merge(data[1], (; d = 0.75)); data[2:end]],
    )
end

@testset "TPS pulse panel coordinates precede normalization and strides" begin
    data = [(; alpha = 1, sign = -1, t) for t in range(0.0; step = 0.05, length = 4401)]
    @test PanelInputs.base_trace(data, 1, -1) == data
    for bad in (data[2:end], reverse(data), [data[1]; merge(data[2], (t = 0.06,)); data[3:end]])
        @test_throws "base pulse time" PanelInputs.base_trace(bad, 1, -1)
    end
end
end
