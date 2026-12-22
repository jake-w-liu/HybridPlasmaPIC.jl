# Linear response of the open magnetized box: cold core, exterior and orbits.
using HybridPlasmaPIC: TPSOpenKinetics as K, TPSOnset, TPSTrapped
using LinearAlgebra, SHA, Test

@testset "tps_open_kinetics: localized Maxwellian response" begin
    cfg = (n = 6, degree = 3, nx = 6, perpendicular_degree = 2)
    c = K.cold_core(; cfg...)
    m = cfg.n * (cfg.degree + 1)
    f = sin.((1:5m) * 0.17) + im * cos.((1:5m) * 0.19)
    s = 0.041 + 0.77im
    j, b = K.cold_action(c, s, f; diagnostics = true)
    @test norm(j) > 1
    @test maximum(abs, b.residual) < 1e-12 * b.work[1]
    @test minimum([b.storage; b.upwind; b.closure]) > 0
    @test K.cold_action(c, s, hcat(f, 2im * f)) ≈ hcat(j, 2im * j)
    @test j ≈ K.cold_action(c, s, f[1:3m])
    @test K.cold_action(c, s, view(hcat(f, f), :, 2)) == j
    @test K.cold_action(c, s, reshape(f, :, 1)) == reshape(j, :, 1)
    @test_throws "invalid DG mesh" K.cold_core(; cfg..., length = big"1e500")
    @test_throws "unrepresentable gyro parameters" K.half_range_exterior(; omega_c = big"1e500")
    # Compute the physical trace at the caller's precision before Float64 storage.
    span = big"37.123456789123456789"
    wide = K.cold_core(; n = 3, degree = 2, nx = 4, length = span)
    @test wide.right[1, 1:3] == Float64.(sqrt.([1, 3, 5] ./ (span / 3)))
    partial = [K.cold_action(K.cold_core(; cfg..., parity = p), s, f) for p in (-1, 1)]
    @test sum(partial) ≈ j
    for (p, jp) in zip((-1, 1), partial), k = 1:3, i = 1:cfg.n, l = 0:cfg.degree
        row(i) = (k - 1) * m + (i - 1) * (cfg.degree + 1) + l + 1
        @test jp[row(cfg.n - i + 1)] ≈ p * (-1)^(l + (k == 1)) * jp[row(i)] atol = 1e-14
    end
    @test_throws "finite Re(λ)>0 required" K.cold_action(c, im, f)
    @test_throws "finite Re(λ)>0 required" K.cold_action(c, Inf, f)
    @test_throws "invalid DG field" K.cold_action(c, s, [NaN; f[2:end]])
    @test_throws "invalid DG field" K.cold_action(c, s, f[2:end])
    @test_throws "invalid reflection sector" K.cold_core(; n = 5, parity = -1)
    @test_throws "invalid DG mesh" K.cold_core(; nx = 3)
end

@testset "tps_open_kinetics: half-range radiation and particle characteristics" begin
    for es in (false, true)
        e = K.half_range_exterior(; nx = 12, perpendicular_degree = 2, electrostatic = es)
        v = e.nodes ./ e.vt
        w = e.weights
        @test all(>(0), w)
        @test issorted(v)
        @test [sum(w), dot(w, v .^ 2), dot(w, abs.(v))] ≈ [1, 1, sqrt(2 / π)]
        @test dot(w, v .^ 10) ≈ 945 # half-line order 6 exact through degree 11
        s = 0.057 + 0.91im
        r = K.scattering(e, s, :right)
        l = K.scattering(e, s, :left)
        @test (r.co, r.ci) == (l.ci, l.co)
        @test r.co * r.co' ≈ I
        @test norm(r.co * r.ci') < 1e-12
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
            @test min(norm(face.fk), norm(face.kf)) > 0
        end
        @test_throws "unknown matching face" K.scattering(e, s, :other)
    end
    @test_throws "requires even nx≥4" K.half_range_exterior(; nx = 3)
    still = (electrostatic = true, ky = 0.0)
    @test_throws "invalid exterior parameters" K.half_range_exterior(; still...)
end

@testset "tps_open_kinetics: causal polynomial-orbit Green function" begin
    # Independent nested time integrals; no lag polynomial or phase recurrence.
    rule = TPSOnset.LegendreRule(96)
    x = (rule.x .+ 1) ./ 2
    w = rule.w ./ 2
    for d in (1, 8), z in (0.0001 + 0.0002im, 0.03 + 4.01im, 52.3 + 10im, 1 + 83im)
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
    @test 1e-3 < audit.minimum_ion_density < 2e-3
    @test audit.face_potential < 1e-10
    @test audit.minimum_ion_density ≈ TPSTrapped.densities(g.src, audit.position).ion atol = 2e-11
    @test_throws "density" K.orbit_model(;
        source = TPSTrapped.reference_source(; corrugation = 50.0),
    )
    @test K._orbit_phi(g.src, big"2.37") ≈ first(TPSTrapped.potential(g.src, 2.37)) atol = 4e-14
    @test all(o -> isfinite(sum(o.width)) && minimum(o.width) > 0 && o.h < 0, g.trapped)
    @test length(g.passing) == 6
    @test all(o -> !o.periodic && o.h > 0, g.passing)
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
    @test iszero(H[:, 3m+1:end])
    @test min(norm(H), norm(Q)) > 0
    @test iszero(T[1:half, 1:half])
    @test iszero(T[half+1:end, half+1:end])
    for i = 1:6
        out = (i-1)*np+1:i*np
        j = mod1(i + 3, 6)
        inc = (j-1)*np+1:j*np
        # Undamped unitary gyro evolution times the causal transit attenuation.
        scale = exp(-real(s) * sum(g.passing[i].width))
        W = T[out, inc] / scale
        @test W' * W ≈ I
    end
    parts = [K.orbit_density(g; population) for population in (:beam, :plateau, :passing)]
    @test K.orbit_density(g) ≈ sum(parts)
    @test_throws "unknown orbit population" K.orbit_action(g, s, f; population = :cold)
    @test_throws "five-component DG field" K.orbit_action(g, s, f[2:end])
    @test_throws "invalid orbit" K.orbit_model(; geometry_order = 6, orbit_degree = 7)
end

# The smallest orbit file: one closed orbit with two legs and one leg for each passing speed.
# `change` replaces one entry by its name.
function geometry_bytes(; change...)
    n, ds, dt, nx, vt = 24, 6, 6, 24, TPSTrapped.VT
    exterior = K.half_range_exterior(; nx, perpendicular_degree = 2)
    v, w = exterior.nodes, exterior.weights
    header = (magic = "TPSORB01", sizes = Int32[n, ds, dt, 1, nx, 2], ripple = 0.5)
    leg = (closed = 1, h = -0.4, width = [0.7, 0.7], cell = Int32[3, 0])
    entries = (; header..., leg..., rest = UInt8[], change...)
    io = IOBuffer()
    write(io, entries.magic, entries.sizes, entries.ripple, v, w)
    function orbit(closed, h, weight, width, cell)
        write(io, Int32(closed), h, weight, Int32(length(width)), width, cell)
        for scale in (1, 2), c in cell
            write(io, fill(iszero(c) ? 0.0 : scale * 0.1, dt, ds))
        end
    end
    orbit(entries.closed, entries.h, 0.3, entries.width, entries.cell)
    foreach(speed -> orbit(0, 0.5 * (speed / vt)^2, 1.0, [1.5], Int32[2]), v)
    write(io, entries.rest)
    return take!(io), v
end

@testset "tps_open_kinetics: orbit geometry from a file" begin
    mktempdir() do dir
        function read_geometry(bytes; digest = bytes2hex(sha256(bytes)))
            write(joinpath(dir, "geometry.bin"), bytes)
            write(joinpath(dir, "geometry.sha256"), digest, " geometry.bin\n")
            return K.read_orbit_geometry(dir)
        end
        bytes, v = geometry_bytes()
        g = read_geometry(bytes)
        closed = only(g.trapped)
        @test (g.n, g.ds, length(g.passing)) == (24, 6, 24)
        @test (closed.periodic, closed.h, closed.weight) == (true, -0.4, 0.3)
        @test (closed.width, closed.cell) == ([0.7, 0.7], [3, 0])
        @test closed.u0[:, :, 1] == fill(0.1, 6, 6)
        @test closed.ux[:, :, 1] == fill(0.2, 6, 6)
        @test [o.h for o in g.passing] ≈ (v ./ TPSTrapped.VT) .^ 2 ./ 2
        @test_throws "bad orbit geometry digest" read_geometry(bytes; digest = "0")
        for (change, message) in (
            ((; magic = "TPSORB02"), "wrong orbit geometry schema"),
            ((; sizes = Int32[24, 5, 6, 1, 24, 2]), "wrong orbit geometry resolution"),
            ((; closed = 0), "invalid geometry for orbit 1"),
            ((; width = [0.7, -0.7]), "invalid orbit-time basis 1"),
            ((; cell = Int32[3, 25]), "invalid orbit-time basis 1"),
            ((; width = [0.7, 0.8]), "invalid closed real orbit"),
            ((; h = 0.4), "invalid closed real orbit"),
            ((; rest = UInt8[1]), "extra data after geometry"),
        )
            @test_throws message read_geometry(first(geometry_bytes(; change...)))
        end
    end
end
