# SHK-RAMP — §11.3 / Phase-10: initial tanh-ramp generator + ramp-width and
# box-length sensitivity scans.
#
# Checks:
#   • initial_ramp! sets sh.Bz to the analytic tanh profile (machine precision),
#   • the CIC-deposited density reproduces the upstream/downstream endpoints
#     (n1 far upstream, n2 far downstream) within particle-statistics noise,
#   • ramp_width_scan returns finite measured widths,
#   • box_length_scan compressions agree across the two largest boxes (<10%).

using HybridPlasmaPIC, Test, Statistics, Random

@testset "SHK-RAMP initial ramp + sensitivity scans" begin
    @test HybridPlasmaPIC._require_all_finite("Bz", [1.0, 2.0], "guard test") === nothing
    @test_throws ErrorException HybridPlasmaPIC._require_all_finite("Bz", [1.0, NaN], "guard")

    @testset "initial_ramp! field + density profile" begin
        N, Lx = 512, 120.0
        x_ramp, width = 60.0, 4.0
        n1, n2 = 1.0, 3.0
        B1, B2 = 1.0, 3.0
        sh = PerpShock(N, Lx; Te = 0.125, γe = 5 / 3, η = 0.02, τ = 0.0, B0 = B1)
        ps = ParticleSet{1,Float64}(256N)
        initial_ramp!(sh, ps, x_ramp, width, n1, n2, B1, B2; rng = MersenneTwister(7))

        Bz_exact = [B1 + (B2 - B1) * 0.5 * (1 - tanh((xi - x_ramp) / width)) for xi in sh.x]
        @test maximum(abs.(sh.Bz .- Bz_exact)) < 1e-12

        # Density endpoints from slab means well clear of the ramp and the SBP
        # boundary nodes: far upstream (x ≫ x_ramp) → n1, downstream → n2.
        up_mask = (sh.x .> x_ramp + 6 * width) .& (sh.x .< Lx - 3.0)
        dn_mask = (sh.x .> 3.0) .& (sh.x .< x_ramp - 6 * width)
        @test any(up_mask) && any(dn_mask)
        n_up = mean(sh.n[up_mask])
        n_dn = mean(sh.n[dn_mask])
        @test abs(n_up - n1) / n1 < 0.05
        @test abs(n_dn - n2) / n2 < 0.05
        @test all(isfinite, sh.Bz)
        @test all(isfinite, sh.n)
    end

    @testset "ramp_width_scan returns finite widths" begin
        @test_throws ArgumentError ramp_width_scan(; widths = (2.0,), nsteps = -1)
        res = ramp_width_scan(;
            widths = (2.0, 8.0),
            N = 256,
            Lx = 120.0,
            nsteps = 40,
            nppc = 48,
            seed = 1,
        )
        @test length(res) == 2
        for r in res
            @test isfinite(r.width_measured) && r.width_measured > 0
            @test isfinite(r.xf) && isfinite(r.n2_meas)
        end
    end

    @testset "box_length_scan compression insensitivity" begin
        @test_throws ArgumentError box_length_scan(; Lxs = (80.0,), N0 = 0)
        @test_throws ArgumentError box_length_scan(; Lxs = (80.0,), Lx0 = NaN)
        @test_throws ArgumentError box_length_scan(; Lxs = (Inf,), N0 = 64, nsteps = 0, nppc = 1)

        res = box_length_scan(;
            Lxs = (120.0, 160.0),
            MA = 4.0,
            N0 = 256,
            Lx0 = 120.0,
            nsteps = 450,
            nppc = 48,
            seed = 1,
        )
        @test length(res) == 2
        @test all(r -> isfinite(r.n2) && r.n2 > 1, res)
        n2_mid, n2_big = res[1].n2, res[2].n2
        rel = abs(n2_big - n2_mid) / n2_mid   # the two largest boxes agree
        @info "box-length compression insensitivity" n2_mid n2_big rel
        @test rel < 0.10
    end
end
