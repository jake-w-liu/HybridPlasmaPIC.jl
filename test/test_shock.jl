# SHK-001 — Rankine–Hugoniot solver. Residuals of all six conservation laws
# must vanish; the hydrodynamic/parallel compression is cross-checked against
# the closed-form gas-dynamic jump  X = (γ+1)M²/((γ−1)M²+2).

using HybridPlasmaPIC, Test, Random

gas_compression(M, γ) = (γ + 1) * M^2 / ((γ - 1) * M^2 + 2)

# stub RNG whose uniform draw is exactly 0.0 — probes the flux_speed a=0
# Rayleigh branch at its rand()==0 corner (reachable with probability 2⁻⁵³)
struct FluxSpeedZeroRNG <: Random.AbstractRNG end
Base.rand(::FluxSpeedZeroRNG, ::Type{Float64}) = 0.0

@testset "SHK-001 Rankine–Hugoniot" begin
    γ = 5 / 3
    resid(sol) = maximum(values(sol.residuals))

    @testset "invalid inputs are rejected" begin
        up = MHDState(1.0, 2.0, 0.0, 0.2, 0.0, 1.0)
        for f in (rankine_hugoniot, rh_branches)
            for badγ in (1.0, NaN)
                @test_throws ArgumentError f(up, badγ)
            end
            for badμ0 in (0.0, NaN)
                @test_throws ArgumentError f(up, γ; μ0 = badμ0)
            end
            # one state per upstream validation message: ρ, ux, uy, p, Bn, Bt
            for up_bad in (
                MHDState(0.0, 2.0, 0.0, 0.2, 0.0, 1.0),
                MHDState(1.0, NaN, 0.0, 0.2, 0.0, 1.0),
                MHDState(1.0, 2.0, NaN, 0.2, 0.0, 1.0),
                MHDState(1.0, 2.0, 0.0, -0.2, 0.0, 1.0),
                MHDState(1.0, 2.0, 0.0, 0.2, NaN, 1.0),
                MHDState(1.0, 2.0, 0.0, 0.2, 0.0, Inf),
            )
                @test_throws ArgumentError f(up_bad, γ)
            end
        end
        @test_throws ArgumentError rh_branches(up, γ; nscan = 0)
    end

    @testset "hydrodynamic and parallel limits match gas compression" begin
        cs = sqrt(γ)                              # ρ = p = 1
        for M in (1.5, 6.0)
            sol = rankine_hugoniot(MHDState(1.0, M * cs, 0.0, 1.0, 0.0, 0.0), γ)
            @test isapprox(sol.X, gas_compression(M, γ); rtol = 1e-8)
            @test resid(sol) < 1e-10
        end
        # B ∥ normal decouples from the flow
        M = 3.0
        sol = rankine_hugoniot(MHDState(1.0, M * cs, 0.0, 1.0, 1.0, 0.0), γ)
        @test isapprox(sol.X, gas_compression(M, γ); rtol = 1e-8)
        @test sol.down.Bt == 0.0                  # tangential field stays zero
        @test resid(sol) < 1e-10
    end

    @testset "perpendicular shock: B_t ∝ ρ, single fast branch" begin
        up = MHDState(1.0, 4.0, 0.0, 1.0, 0.0, 0.5)
        sol = rankine_hugoniot(up, γ)
        @test sol.X > 1
        @test isapprox(sol.down.Bt, sol.X * up.Bt; rtol = 1e-10)
        @test resid(sol) < 1e-10
        brs = rh_branches(up, γ)
        @test length(brs) >= 1
        @test all(b -> resid(b) < 1e-10 && b.X > 1, brs)
        # the fast (largest-X) branch matches rankine_hugoniot
        @test isapprox(maximum(b.X for b in brs), sol.X; rtol = 1e-6)
    end

    @testset "oblique fast shock: compressed, decelerated, heated, B amplified" begin
        up = MHDState(1.0, 4.0, 0.0, 1.0, 0.5, 0.5)
        sol = rankine_hugoniot(up, γ)
        @test sol.X > 1
        @test sol.down.ρ ≈ sol.X * up.ρ
        @test sol.down.ux ≈ up.ux / sol.X         # mass conservation
        @test sol.down.ux < up.ux
        @test sol.down.p > up.p
        @test sol.down.Bt > up.Bt                 # fast shock amplifies tangential field
        @test sol.down.Bn == up.Bn                # normal B continuous
        @test resid(sol) < 1e-10
        # rh_branches tracks every oblique branch; each satisfies the jumps
        brs = rh_branches(MHDState(1.0, 3.0, 0.0, 1.0, 0.6, 0.6), γ)
        @test length(brs) >= 1
        @test all(b -> resid(b) < 1e-10, brs)
    end

    @testset "switch-on window (Bt₁ = 0 bifurcation)" begin
        # field-aligned low-β upstream INSIDE the switch-on window: M_An² = 2.25 ∈
        # (1, (γ+1)/(γ−1) = 4), β = 0.02. The physical downstream is the switch-on
        # branch X = M_An², Bt₂ = √(17/12) from the energy jump; the gasdynamic
        # root here crosses the Alfvén point (1→4) and is non-evolutionary.
        up = MHDState(1.0, 1.5, 0.0, 0.01, 1.0, 0.0)
        Bt2_ref = sqrt(17 / 12)                     # 1.190238…
        brs = rh_branches(up, γ)
        @test length(brs) >= 2                      # gasdynamic root AND switch-on
        @test all(b -> resid(b) < 1e-10 && b.X > 1, brs)
        so = only(b for b in brs if b.down.Bt > 0.1)
        @test isapprox(so.X, 2.25; rtol = 1e-6)
        @test isapprox(so.down.Bt, Bt2_ref; rtol = 1e-6)
        @test isapprox(so.down.ux, 2 / 3; rtol = 1e-6)
        @test isapprox(so.down.uy, 2 / 3 * Bt2_ref; rtol = 1e-6)
        @test isapprox(so.down.p, 0.5516666666666666; rtol = 1e-6)
        # the single-solution API selects the evolutionary (switch-on) branch
        sol = rankine_hugoniot(up, γ)
        @test isapprox(sol.X, 2.25; rtol = 1e-6)
        @test isapprox(sol.down.Bt, Bt2_ref; rtol = 1e-6)
        @test resid(sol) < 1e-10
        # outside the window (M_An² = 9 > 4) no spurious switch-on branch appears
        brs_out = rh_branches(MHDState(1.0, 3.0, 0.0, 0.01, 1.0, 0.0), γ)
        @test all(b.down.Bt == 0 for b in brs_out)
    end
end

@testset "flux_speed stays finite when rand() returns exactly 0" begin
    # The a=0 Rayleigh inverse CDF must invert on 1−U ∈ (0,1] (log1p), not
    # log(U) = −Inf; the drifting (a ≠ 0) bisection branch must be finite too.
    for a in (0.0, 2.0)
        s = flux_speed(FluxSpeedZeroRNG(), a, 1.0)
        @test isfinite(s)
        @test s >= 0
    end
end
