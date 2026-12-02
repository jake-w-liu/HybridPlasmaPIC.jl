using HybridPlasmaPIC: TPSOpenKinetics as K, TPSOnset, TPSTrapped
using LinearAlgebra
using Test

@testset "tps_open_kinetics: causal polynomial-orbit Green function" begin
    # Independent nested time integrals; no lag polynomial or phase recurrence.
    rule = TPSOnset.LegendreRule(96)
    x = (rule.x .+ 1) ./ 2
    w = rule.w ./ 2
    for d in (1, 6, 8), z in (0.0001 + 0.0002im, 0.03 + 4.01im, 52.3 + 10im, 1 + 83im)
        τ = 1.7
        p = K.PhaseRule(d)
        s = z / τ
        _, lm, lp, dd = K._phase(p, s, [τ])
        P = K._legendre(rule.x, d)
        inner = zeros(ComplexF64, length(x), d)
        for i in eachindex(x)
            u = x[i] .* x
            inner[i, :] = K._legendre(2 .* u .- 1, d)' * (w .* x[i] .* exp.(-z .* (x[i] .- u)))
        end
        @test lm[:, 1] ≈ τ .* (P' * (w .* exp.(-z .* x))) atol = 8e-14
        @test lp[:, 1] ≈ τ .* (P' * (w .* exp.(-z .* (1 .- x)))) atol = 8e-14
        @test dd[:, :, 1] ≈ τ^2 .* (P' * (w .* inner)) atol = 1e-13
        @test eigmin(Hermitian((dd[:, :, 1] + dd[:, :, 1]') / 2)) > 0
    end
    # A constant physical drive on a closed orbit gives the exact state 1/s,
    # even after multiple turns at a weakly damped bounce resonance.
    p = K.PhaseRule(4)
    wdt = [0.71, 1.84, 1.84, 0.71]
    poles = (0.033 + 0.6im, 0.0001 + im * 2π / sum(wdt))
    o = K.OrbitLegs(true, -0.4, 0.25, wdt, [1, 2, 2, 1], zeros(4, 2, 4), zeros(4, 2, 4))
    f = zeros(ComplexF64, 4, 1, 4)
    f[1, :, :] .= 1
    for s in poles
        y = K._propagate(p, s, o, f)
        @test y[1, 1, :] ≈ wdt ./ s rtol = 8e-12
        @test maximum(abs, y[2:end, :, :]) < 8e-12
    end
end

@testset "tps_open_kinetics: physical open and closed velocity orbits" begin
    g = K.orbit_model(;
        n = 4,
        degree = 2,
        orbit_degree = 2,
        energy_order = 4,
        orbit_subcells = 1,
        energy_panel_width = 24.0,
        geometry_order = 12,
        exterior_nx = 6,
        perpendicular_degree = 1,
    )
    m = g.n * g.ds
    s = 0.041 + 0.793im
    f = sin.((1:5m) * 0.17) + im * cos.((1:5m) * 0.09)
    function reflected(f, signs)
        r = copy(f)
        d = g.ds
        for (j, sign) in enumerate(signs), c = 1:g.n, l = 0:d-1
            r[(j-1)*m+(c-1)*d+l+1] = sign * (-1)^l * f[(j-1)*m+(g.n-c)*d+l+1]
        end
        return r
    end
    audit = K.audit_open_source(g.src)
    @test 1e-3 < audit.minimum_ion_density < 2e-3 && audit.face_potential < 1e-10
    @test audit.minimum_ion_density ≈ TPSTrapped.densities(g.src, audit.position).ion atol = 2e-11
    @test_throws ArgumentError K.orbit_model(;
        source = TPSTrapped.reference_source(; corrugation = 50.0),
    )
    @test K._orbit_phi(g.src, big"2.37") ≈ first(TPSTrapped.potential(g.src, 2.37)) atol = 4e-14
    @test all(o -> isfinite(sum(o.width)) && minimum(o.width) > 0 && o.h < 0, g.trapped)
    @test length(g.passing) == 6 && all(o -> !o.periodic && o.h > 0, g.passing)
    j = K.orbit_action(g, s, f)
    @test K.orbit_matrix(g, s) * f ≈ j rtol = 2e-12
    @test K.orbit_matrix(g, s; population = :passing)[:, 3m+1:5m] == zeros(3m, 2m)
    np = length(g.beta)
    jb = K.orbit_action(g, s, f; population = :beam)
    plateau = K.orbit_action(g, s, f; population = :plateau)
    jp = K.orbit_action(g, s, f; population = :passing)
    @test minimum(norm.((jb, plateau, jp))) > 0
    @test j ≈ jb + plateau + jp rtol = 1e-12
    @test K.orbit_action(g, s, reflected(f, [-1, 1, 1, -1, -1])) ≈ reflected(j, [-1, 1, 1]) rtol =
        5e-10
    @test real(dot(f[1:3m], jp)) > 0
    magnetic = copy(f)
    magnetic[1:3m] .= 0
    @test iszero(K.orbit_action(g, s, magnetic; population = :passing))
    @test norm(K.orbit_action(g, s, magnetic; population = :trapped)) > 0
    @test K.orbit_action(g, s, hcat(f, im * f)) ≈ hcat(j, im * j)
    Q, T, H = K.passing_traces(g, s)
    half = size(T, 1) ÷ 2
    @test iszero(H[:, 3m+1:end]) && norm(H) > 0 && norm(Q) > 0
    @test iszero(T[1:half, 1:half]) && iszero(T[half+1:end, half+1:end])
    for i = 1:6
        out = (i-1)*np+1:i*np
        j = mod1(i + 3, 6)
        inc = (j-1)*np+1:j*np
        # Undamped unitary gyro evolution times the causal transit attenuation.
        scale = exp(-real(s) * sum(g.passing[i].width))
        W = T[out, inc] / scale
        @test W' * W ≈ I
    end
    @test K.orbit_density(g) ≈
          sum(K.orbit_density(g; population = k) for k in (:beam, :plateau, :passing))
    @test_throws ArgumentError K.orbit_action(g, s, f; population = :cold)
    @test_throws ArgumentError K.orbit_action(g, im, f)
    @test_throws ArgumentError K.orbit_action(g, s, f[2:end])
    @test_throws ArgumentError K.orbit_model(; geometry_order = 6, orbit_degree = 7)
    mktempdir() do dir
        write(joinpath(dir, "geometry.bin"), "wrong")
        write(joinpath(dir, "geometry.sha256"), "bad geometry.bin\n")
        @test_throws ErrorException K.read_orbit_geometry(dir)
    end
end
