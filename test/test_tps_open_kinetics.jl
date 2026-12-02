using HybridPlasmaPIC: TPSOpenKinetics as OK
using LinearAlgebra
using Test

@testset "tps_open_kinetics: localized Maxwellian response" begin
    cfg = (n = 6, degree = 3, nx = 6, perpendicular_degree = 2)
    c = OK.cold_core(; cfg...)
    m = cfg.n * (cfg.degree + 1)
    f = sin.((1:5m) * 0.17) + im * cos.((1:5m) * 0.19)
    s = 0.041 + 0.77im
    j, b = OK.cold_action(c, s, f; diagnostics = true)
    @test norm(j) > 1
    @test maximum(abs, b.residual) < 1e-12 * b.work[1]
    @test minimum([b.storage; b.upwind; b.closure]) > 0
    @test OK.cold_action(c, s, hcat(f, 2im * f)) ≈ hcat(j, 2im * j)
    @test j ≈ OK.cold_action(c, s, f[1:3m])
    partial = [OK.cold_action(OK.cold_core(; cfg..., parity = p), s, f) for p in (-1, 1)]
    @test sum(partial) ≈ j
    for (p, jp) in zip((-1, 1), partial), k = 1:3, i = 1:cfg.n, l = 0:cfg.degree
        row(i) = (k - 1) * m + (i - 1) * (cfg.degree + 1) + l + 1
        @test jp[row(cfg.n - i + 1)] ≈ p * (-1)^(l + (k == 1)) * jp[row(i)] atol = 1e-14
    end
    @test_throws ArgumentError OK.cold_action(c, im, f)
    @test_throws ArgumentError OK.cold_action(c, Inf, f)
    @test_throws ArgumentError OK.cold_action(c, s, [NaN; f[2:end]])
    @test_throws ArgumentError OK.cold_action(c, s, f[2:end])
    @test_throws ArgumentError OK.cold_core(; n = 5, parity = -1)
    @test_throws ArgumentError OK.cold_core(; nx = 3)
end
