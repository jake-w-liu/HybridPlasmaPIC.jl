# Analytic oracles: Gaussian equilibrium moments/Frullani sheet integral,
# normal Hamiltonian energy along a reflected orbit, cubic polynomial reproduction.
module TPSSurfaceLayerTests

using HybridPlasmaPIC: TPSSurface as S, TPSSurfaceLayer as L
using LinearAlgebra: dot
using Test

@testset "TPS surface layer: equilibrium and exact characteristics" begin
    f, control = S.MatchedFamily(), S.MatchedFamily(alpha = 0)
    @test L.equilibrium(f, 0, 0).density == 1
    @test L.equilibrium(f, 0, 0).current == 0
    x = range(-4, 32; length = 3601)
    for y in (-3, 0, 2, 8)
        p, q = L.equilibrium(f, y, 1), L.equilibrium(control, y, 1)
        @test p.V ≈ exp(-y)
        @test p.density ≈ q.density
        @test q.current == 0
    end
    jy = [L.equilibrium(f, y, 1).current for y in x]
    I = (sum(jy) - (first(jy) + last(jy)) / 2) * step(x)
    @test minimum(jy) < 0 < maximum(jy)
    @test I ≈ f.U * log1p(-f.d^2) / 4 atol = 4e-13
    @test I ≈ L.sheet_current(f, 1) atol = 4e-13
    @info "layer integrated particle current per width" measured = I
    for ell in (0.01, 0.4, 1.0), x in (-0.3ell, 0.0, 1.0, 75.0), v in (-0.5, 0.0, 0.8)
        p(t) = L.reflected_position(x, v, t, ell)
        E = v^2 / 2 + exp(-x / ell)
        @test p(0) ≈ x atol = 1e-13
        for t in (0.3, 12.0, 100.0)
            h = 1e-5
            vel = (p(t - h) - p(t + h)) / (2h)
            @test vel^2 / 2 + exp(-p(t) / ell) ≈ E atol = 2e-8
        end
    end
    # Energy and a symmetric velocity average alone do not distinguish the
    # forward trajectory from the required backward trajectory.
    for v in (-1.3, 1.3)
        x, ell, h = 0.4, 0.3, 1e-5
        y(t) = L.reflected_position(x, v, t, ell)
        @test (-3y(0) + 4y(h) - y(2h)) / (2h) ≈ -v atol = 2e-8
        if v > 0
            V = exp(-x / ell)
            E = V + v^2 / 2
            turn_time = 2ell * asinh(v / sqrt(2V)) / sqrt(2E)
            @test y(turn_time) ≈ -ell * log(E) atol = 8e-15
            @test y(2turn_time) ≈ x atol = 8e-15
        end
    end
    @test L.reflected_position(90.0, 1.0, 200.0, 0.01) > 100 # V(x) underflows, still reflects
    @test L.reflected_position(0.2, 1.0, 0.6, 0.0) ≈ 0.4
    @test_throws ArgumentError L.reflected_position(NaN, 0, 0, 1)
    @test_throws ArgumentError L.reflected_position(1, Inf, 0, 1)
    @test_throws ArgumentError L.reflected_position(1, 0, -1, 1)
    @test_throws ArgumentError L.equilibrium(f, 0, -1)
    @test_throws DomainError L.equilibrium(f, -1, 0)
end

@testset "TPS layer clamped cubic basis and derivatives on nonuniform knots" begin
    b = L._splines([-2.0, -0.45, 0.2, 0.23, 1.055, 4.1])
    # Convert real coordinates at the factory, not at the storage boundary.
    wide = BigFloat.(b.edges)
    @test L._splines(view(wide, :)).knots == b.knots
    @test_throws MethodError L._Splines(wide, b.knots, b.spans, b.x)
    # The cubic blossom of x³ at consecutive triples gives its exact coefficients.
    c = [prod(b.knots[i+1:i+3]) for i in eachindex(b.x)]
    for x in [b.x; b.edges; range(-2, 4.1; length = 41)]
        B, D, DD = (L._basis(b, x, i) for i = 0:2)
        @test sum(B) ≈ 1 atol = 1e-14
        @test sum(D) ≈ 0 atol = 3e-14
        @test sum(DD) ≈ 0 atol = 2e-12
        @test dot(B, c) ≈ x^3 atol = 5e-14
        @test dot(D, c) ≈ 3x^2 atol = 5e-14
        @test dot(DD, c) ≈ 6x atol = 2e-13
    end
    # Apply the assembled collocation rows
    # to the same analytic cubic; the vacuum rows are not Poisson rows.
    k = 0.13
    B, P = L._collocation(b, k)
    target = @. 6 * b.x - k^2 * b.x^3
    target[1] = 3b.x[1]^2 - k * b.x[1]^3
    target[end] = 3b.x[end]^2 + k * b.x[end]^3
    @test size(B) == size(P) == (length(c), length(c))
    @test B * c ≈ b.x .^ 3 atol = 5e-14
    @test P * c ≈ target atol = 3e-12 rtol = 0
    @test_throws ArgumentError L._splines([0, 0, 1])
    @test_throws DomainError L._basis(b, -3)
end

@testset "TPS layer time kernel against independent homogeneous dielectric" begin
    # For exp(iqx), Maxwellian averaging gives exp(-(qσ_n τ)^2/2).
    # The density response equals (q²+k²)(ε−1) from the independent, rotated
    # contour bulk dielectric. An incorrect causal sign or anisotropy term fails.
    f = S.MatchedFamily()
    for k in (0.1, -0.1), qx in (0.0, 0.52), ω in (0.81 + 0.023im, 0.78 - 0.012im)
        s2 = 1 - f.U^2
        Q = L._quadrature(abs(k), sqrt(s2), 6, 0.8, 12, 10.0, 9.0)
        @test sum(Q.vw) ≈ 1 atol = 4e-14
        @test sum(Q.vw .* Q.v .^ 2) ≈ 1 atol = 4e-14
        @test sum(Q.vw .* Q.v .^ 4) ≈ 3 atol = 6e-13
        numeric = sum(S._populations(f)) do (w, u, sn)
            avg = sum(
                tw * exp(-0.5 * (qx * sn * t)^2) * L._timeweight(t, ω - k * u, k^2, s2, sn^2) for (t, tw) in zip(Q.t, Q.tw)
            )
            w * (1 / sn^2 + avg)
        end
        bulk = (qx^2 + k^2) * (S.bulk_dielectric(f, qx, k, ω) - 1)
        @test numeric ≈ bulk atol = 2e-12
    end
end

@testset "TPS layer kinetic field modes and controls" begin
    f = S.MatchedFamily()
    cfg = (h = 0.36, wall_points = 3, time_scale = 1.6, velocity_order = 8)
    m = L.build_layer(0.3; cfg...)
    # The private response must not silently copy or convert a foreign workspace.
    args = map(fieldnames(typeof(m))) do name
        name === :B ? view(m.B, :, :) : getfield(m, name)
    end
    @test_throws MethodError L.LayerResponse(args...)
    n = length(m.basis.x)
    Q = L._quadrature(m.a, sqrt(1 - f.U^2), 4, cfg.time_scale, cfg.velocity_order, 9.0, 8.5)
    # Independent direct quadrature of all local spline entries incl. both
    # exponential continuations (no cached buckets, no flattened row indices).
    for tab in m.tables, i in (2, m.anchor, n - 1), t in (1, length(Q.t) ÷ 2, length(Q.t))
        avg = zeros(n)
        for (v, w) in zip(Q.v, Q.vw)
            y = L.reflected_position(m.basis.x[i], tab.sn * v, Q.t[t], m.ell)
            yc = clamp(y, first(m.basis.edges), last(m.basis.edges))
            avg .+= (w * exp(-m.a * abs(y - yc))) .* L._basis(m.basis, yc)
        end
        @test tab.table[t, (i-1)*n+1:i*n] ≈ avg atol = 3e-14
    end
    pp, pm = (L.layer_pole(m, d) for d in (1, -1))
    cp, cm = (L.layer_pole(m, d; control = true) for d in (1, -1))
    @test imag(pp.omega) > imag(pm.omega) > 0
    @test abs(pp.omega - pm.omega) > 3e-3
    @test cp.omega ≈ cm.omega atol = 1e-11
    @test cp.phi ≈ cm.phi atol = 1e-10
    @test maximum(abs, pp.phi - pm.phi) > 0.005
    @test pp.phi ≈ m.B * pp.coefficients
    @test dot(m.normalization, pp.coefficients) ≈ 1 atol = 2e-13
    for (i, sgn) in ((1, 1), (n, -1))
        @test dot(L._basis(m.basis, m.basis.x[i], 1), pp.coefficients) ≈ sgn * m.a * pp.phi[i] atol =
            5e-12
    end
    @test maximum(p.equation_error for p in (pp, pm, cp, cm)) < 1e-10
    @test maximum(p.unscaled_error for p in (pp, pm, cp, cm)) < 3e-6
    @test_throws ErrorException L.layer_pole(m, 1; maxiter = 1)
    @test_throws ArgumentError L.layer_pole(m, 2)
    @test_throws ArgumentError L.layer_pole(m, 1; guess = Inf)
    @test_throws ArgumentError L.build_layer(0.0; cfg..., max_table_bytes = 1)
    for params in (
        (kabs = 0.0,),
        (left_potential = 0.7,),
        (velocity_order = 1,),
        (time_scale = NaN,),
        (h = -1.0,),
    )
        @test_throws ArgumentError L.build_layer(0.3; params...)
    end
    @info "coarse CI reflecting layer eigenmodes" plus = pp.omega minus = pm.omega control =
        cp.omega
end

@testset "TPS layer independent hard-wall limit" begin
    f = S.MatchedFamily()
    target = S.surface_pole(f, 0.1).omega
    cfg = (wall_points = 3, time_scale = 1.0, velocity_order = 12)
    # Isolate spatial convergence of the true ℓ=0 reflected orbit, holding
    # time and velocity fixed. Compare to the q-integral, not a stored pole.
    w = [L.layer_pole(L.build_layer(0.0; h, cfg...), 1).omega for h in (0.3, 0.16)]
    @info "layer specular collocation vs q-integral" coarse = w[1] fine = w[2] target
    @test abs(w[2] - target) < abs(w[1] - target) < 4e-3
    @test abs(w[2] - target) < 1e-3
    edges, extended = (L._breaks(0.1, 0.3, 0.1, 8, r, l) for (r, l) in ((7.0, 45.0), (10.0, 60.0)))
    @test all(in(extended), edges)
    @test first(extended) < first(edges) && last(extended) > last(edges)
end

@testset "TPS layer rejects an unscaled-equation failure" begin
    # An ultra-narrow Float64 stress mesh has rows ∝ ℓ⁻². A tiny scaled
    # residual alone must not certify a physical Poisson eigenmode.
    m = L.build_layer(1e-5; h = 0.4, wall_points = 3, time_scale = 2.0, velocity_order = 6)
    @test_throws "unresolved unscaled layer equations" L.layer_pole(m, 1)
end

end # module TPSSurfaceLayerTests
