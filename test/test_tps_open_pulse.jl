using Test, LinearAlgebra
using HybridPlasmaPIC: TPSOpenPulse as P
@testset "P2 pulse, lead and reflection" begin
    mesh = P.lead_mesh(24)
    @test mesh.nt == 114
    @test mesh.dx ≈ 4 / 3
    @test mesh.sigma == reverse(mesh.sigma)
    @test extrema(mesh.sigma) == (0, 0.5)
    @test all(iszero, mesh.sigma[abs.(mesh.x).<40])
    @test all(==(0.5), mesh.sigma[abs.(mesh.x).>72])
    @test_throws ArgumentError P.lead_mesh(10)
    @test_throws ArgumentError P.lead_mesh(24; ramp = 38)
    a, b = P.pulse_source(true), P.pulse_source(false)
    @test a.core_density == b.core_density
    @test a.beam_amplitude > b.beam_amplitude == 0
    m = 8mesh.nt
    F = P.initial_field(mesh, 8)
    Fp = P.initial_field(mesh, 8; parity = 1)
    Fm = P.initial_field(mesh, 8; parity = -1)
    @test F ≈ Fp + Fm
    @test iszero(F[1:5m])
    @test abs(dot(Fp, Fm)) < 1e-35
    @test norm(P.fold(Fp, mesh.nt, 8, 1)) ≈ norm(Fp)
    @test iszero(P.fold(Fp, mesh.nt, 8, -1))
    # An independent integral of Bz² on the whole line.
    exact = 1e-20 * sqrt(pi) * (1 + exp(-36) * cos(4.2))
    enriched = P.initial_field(mesh, 12)
    @test norm(P.initial_field(mesh, 6))^2 < norm(F)^2 < exact
    @test norm(enriched)^2 ≈ exact rtol = 2e-14
    @test reshape(enriched, 12, :)[1:8, :] ≈ reshape(F, 8, :)
end

@testset "Projected phase memory and six-field midpoint" begin
    g = P.K.OrbitLegs(true, -30.0, 2.0, [0.3, 0.7, 2.0], [1, 2, 1], zeros(3, 2, 3), zeros(3, 2, 3))
    a = P.K.PhaseRule(3)
    X = reshape([sin(i) + im * cos(i / 2) for i = 1:9], 3, 3)
    for periodic in (false, true)
        o = P.K.OrbitLegs(periodic, g.h, g.weight, g.width, g.cell, g.u0, g.ux)
        z = 2.3 + 0.51im
        A = P._kernel(a, o, z, fill(0.2, 3))
        out = copy(X)
        P._resolve!(out, A, out, Val(3))
        ref = P.K._propagate(a, z + 0.2, o, reshape(X, 3, 1, 3))
        @test out ≈ reshape(ref, 3, 3) rtol = 1e-13
    end
    o = P.K.OrbitLegs(
        false,
        -1.0,
        0.5,
        [0.3, 1.8],
        [1, 2],
        reshape(collect(1.0:12), 3, 2, 2),
        reshape(sin.(1:12), 3, 2, 2),
    )
    r = P._split(o, 4)
    @test r.cell == repeat(o.cell; inner = 4)
    @test sum(r.width) ≈ sum(o.width)
    for j = 1:2
        # Restriction conserves the mass inner product of each pair of fields.
        function inner(o, list)
            return sum(
                o.u0[:, :, i]' * Diagonal(o.width[i] ./ [1, 3, 5]) * o.ux[:, :, i] for i in list
            )
        end
        @test inner(o, [j]) ≈ inner(r, (j-1)*4+1:j*4) rtol = 1e-13
    end
    opt = (;
        n = 8,
        degree = 1,
        maxwell_degree = 2,
        orbit_degree = 2,
        energy_order = 4,
        energy_panel_width = 20.0,
        orbit_subcells = 1,
        geometry_order = 10,
        exterior_nx = 8,
        cold_nx = 4,
        perpendicular_degree = 1,
        phase_subdivisions = 2,
    )
    m = P.pulse_model(; opt...)
    @test iszero(m.a.state) && all(o -> iszero(o.state), m.os)
    @test !iszero(m.field)
    for i = 1:3
        r = P.step!(m; audit = true)
        @test r.defects.maxwell_relative < 4e-12
        @test r.defects.energy_relative < 2e-11
        @test r.defects.loss >= 0
        @test all(isfinite, P.weak_constraints(m, r))
        @test !iszero(m.a.state)
        @test any(o -> !iszero(o.state), m.os)
    end
    # Exact reflection reduction versus decomposing the generic off-center pulse.
    for p in (-1, 1)
        b = P.pulse_model(; opt..., parity = p)
        for i = 1:3
            P.step!(b)
        end
        @test P.fold(b.field, b.mesh.nt, b.d, p) ≈ P.fold(m.field, m.mesh.nt, m.d, p) rtol = 2e-12
        @test norm(P.fold(b.field, b.mesh.nt, b.d, -p)) < 2e-22 * norm(b.field)
    end
    @test_throws ArgumentError P.pulse_model(; phase_subdivisions = 0)
    @test_throws ArgumentError P.pulse_model(; dt = nextfloat(0.0))
    @test_throws ArgumentError P.pulse_model(; dt = big"1e500")
end

@testset "Unseeded temporal mode extraction" begin
    dt = 0.5
    t = collect(0.0:200.0)
    p = 1
    nt = 2
    d = 1
    λ = [0.024 + 0.893im, -0.009 + 0.73im]
    samples = 2 / dt .* atanh.(dt / 2 .* λ)
    f = zeros(ComplexF64, 6nt * d, length(t))
    sector = P._sector(nt, d, p)
    for (i, a) in enumerate((1, 6))
        L = exp.(samples[i] .* t)
        f[sector.l[a], :] = L
        f[sector.r[a], :] = sector.v[a] .* L
    end
    u = P.pulse_dmd(t, f, nt, d, dt, p; window = 150.0, ranks = (2, 9))
    @test length(u.fits) == 2
    for v in u.fits
        @test v.rank == 2
        @test all(l -> minimum(abs.(v.mapped .- l)) < 2e-13, λ)
        @test maximum(v.residual) < 2e-12
    end
    b = P.band_amplitudes(t, f, nt, d, dt, p)
    @test b.centers == [63.5, 83.5, 103.5, 123.5]
    @test all(>(0), b.amplitudes)
    @test P._slope(b.centers, log.(b.amplitudes)) ≈ real(samples[1]) rtol = 1e-11
    @test_throws ArgumentError P.pulse_dmd(t, zero(f), nt, d, dt, p)
    @test_throws ArgumentError P.pulse_dmd(vcat(1.0, t[2:end]), f, nt, d, dt, p)
    @test_throws ArgumentError P.band_amplitudes(t, f, nt, d, dt, p; lo = 0.9001, hi = 0.9002)
end

module TPSPulseHistoryTest
using Test
include(joinpath(@__DIR__, "..", "benchmark", "tps_papers", "p2pulse", "compare.jl"))

@testset "completed snapshot time and exact size before allocation" begin
    mktempdir() do dir
        fields = zeros(ComplexF64, 12, 3)
        fields[end, :] .= 1
        path = joinpath(dir, "fields.c128")
        write(path, fields)
        meta = Dict{String,Any}(
            "complete" => true,
            "n" => 2,
            "maxwell_degree" => 0,
            "count" => 3,
            "dt" => 0.5,
            "snapshot_dt" => 1.0,
            "tmax" => 2.0,
            "field_sha256" => bytes2hex(open(sha256, path)),
        )
        save() = open(io -> TOML.print(io, meta), joinpath(dir, "run.toml"), "w")
        save()
        _, t, actual = history(dir)
        @test actual == fields && t == 0:2
        meta["tmax"] = 2.25
        save()
        @test_throws "time grid" history(dir)
        meta["tmax"] = 2.0
        meta["n"] = 1_000_000
        save()
        @test_throws "snapshot byte count" history(dir)
    end
end
@testset "every compared DMD profile has complete finite coefficients" begin
    mktempdir() do dir
        path = joinpath(dir, "nonprincipal.c128")
        profile = ones(ComplexF64, 8, 12, 6)
        write(path, profile)
        @test read_blind_profile(path, 8, 24) == profile
        open(io -> write(io, UInt8(0)), path, "a")
        @test_throws "byte count" read_blind_profile(path, 8, 24)
        profile[end] = NaN
        write(path, profile)
        @test_throws "invalid blind DMD profile" read_blind_profile(path, 8, 24)
    end
end

end
