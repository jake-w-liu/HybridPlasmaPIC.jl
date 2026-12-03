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
    @test OK.cold_action(c, s, view(hcat(f, f), :, 2)) == j
    @test OK.cold_action(c, s, reshape(f, :, 1)) == reshape(j, :, 1)
    @test_throws ArgumentError OK.cold_action(c, s, zeros(5m, 0))
    @test_throws ArgumentError OK.cold_core(; cfg..., length = big"1e500")
    @test_throws ArgumentError OK.half_range_exterior(; omega_c = big"1e500")
    # Compute the physical trace at the caller's precision before Float64 storage.
    span = big"37.123456789123456789"
    wide = OK.cold_core(; n = 3, degree = 2, nx = 4, length = span)
    @test wide.right[1, 1:3] == Float64.(sqrt.([1, 3, 5] ./ (span / 3)))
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

@testset "tps_open_kinetics: half-range radiation and particle characteristics" begin
    for es in (false, true)
        e = OK.half_range_exterior(; nx = 12, perpendicular_degree = 2, electrostatic = es)
        v = e.nodes ./ e.vt
        w = e.weights
        @test all(>(0), w) && issorted(v)
        @test sum(w) ≈ 1 && dot(w, v .^ 2) ≈ 1 && dot(w, abs.(v)) ≈ sqrt(2 / π)
        @test dot(w, v .^ 10) ≈ 945 # half-line order 6 exact through degree 11
        s = 0.057 + 0.91im
        r = OK.scattering(e, s, :right)
        l = OK.scattering(e, s, :left)
        @test r.co == l.ci && r.ci == l.co
        @test r.co * r.co' ≈ I && norm(r.co * r.ci') < 1e-12
        @test r.dimension == size(r.co, 1)
        @test maximum((
            r.relation_residual,
            r.invariance_residual,
            l.relation_residual,
            l.invariance_residual,
        )) < 1e-10
        for face in (r, l)
            # Outward power positive on the decaying spatial subspace.
            nf = size(face.ff, 1)
            o = face === r ? (e.speeds .> 0) : (e.speeds .< 0)
            out = vcat(fill(0.5, nf), 0.5 * e.vt .* sqrt.(abs.(e.speeds[o])))
            inc = vcat(fill(0.5, nf), 0.5 * e.vt .* sqrt.(abs.(e.speeds[.!o])))
            @test opnorm(Diagonal(inc) * face.reflection * Diagonal(inv.(out))) < 1
            @test norm(face.fk) > 0 && norm(face.kf) > 0
        end
        @test_throws ArgumentError OK.scattering(e, s, :other)
        @test_throws ArgumentError OK.scattering(e, -s, :right)
    end
    @test_throws ArgumentError OK.half_range_exterior(; nx = 3)
    @test_throws ArgumentError OK.half_range_exterior(; electrostatic = true, ky = 0.0)
end
