# Jump conditions of a coplanar shock in its rest frame.
using HybridPlasmaPIC, Test, Main.TestSupport

# Fluxes of mass, normal field, tangential field, both momenta and energy through the shock.
function fluxes(s, γ, μ0)
    ρ, ux, uy, p, Bn, Bt = Rational{BigInt}.((s.ρ, s.ux, s.uy, s.p, s.Bn, s.Bt))
    induction = ux * Bt - uy * Bn
    enthalpy = γ / (γ - 1) * p
    return [
        ρ * ux,
        Bn,
        induction,
        ρ * ux^2 + p + (Bt^2 - Bn^2) / 2μ0,
        ρ * ux * uy - Bn * Bt / μ0,
        ux * (ρ * (ux^2 + uy^2) / 2 + enthalpy) + induction * Bt / μ0,
    ]
end

function check_shock(shock, up, γ, μ0)
    T = typeof(up.ρ)
    # The terms of these states are at most of order 100 and nearly cancel in some fluxes.
    @test fluxes(shock.down, γ, μ0) ≈ fluxes(up, γ, μ0) rtol = 64eps(T)
    @test shock.down.ρ ≈ shock.X * up.ρ rtol = 2eps(T)
    @test maximum(shock.residuals) <= 64eps(T)
end

@testset "Compression without a tangential field in $T" for T in (Float32, Float64)
    # A field along the normal does not change a gas-dynamic shock.
    for (ρ, ux, p, γ, Bn) in ((1.3, 4, 0.9, 5 / 3, 0), (1.3, 2, 0.9, 1.4, 0), (0.5, 3, 0.3, 2, 0.4))
        up = MHDState{T}(ρ, ux, 0.2, p, Bn, 0)
        M2 = up.ρ * Float64(up.ux)^2 / (T(γ) * Float64(up.p))
        shock = rankine_hugoniot(up, γ)
        @test shock.X ≈ (γ + 1) * M2 / ((γ - 1) * M2 + 2) rtol = 16eps(T)
        @test shock.down.p / up.p ≈ 1 + 2γ / (γ + 1) * (M2 - 1) rtol = 16eps(T)
        @test shock.down.Bt == 0
        check_shock(shock, up, T(γ), 1)
    end
end

@testset "All fluxes are continuous across perpendicular and oblique shocks" begin
    for (Bn, Bt) in ((0, 1.5), (0.6, -0.5)), μ0 in (1, 2)
        up = MHDState(1.3, 4.0, -0.7, 0.9, Float64(Bn), Bt)
        shock = rankine_hugoniot(up, 5 / 3; μ0)
        @test 1 < shock.X < 4
        check_shock(shock, up, 5 / 3, μ0)
        Bn == 0 && @test shock.down.Bt ≈ shock.X * Bt rtol = 8eps()
        @test only(rh_branches(up, 5 / 3; μ0)).X ≈ shock.X rtol = 1e-12
    end
end

@testset "One upstream state can have several shocks" begin
    up = MHDState(1.0, 1.2, 0.0, 0.01, 1.0, 0.05)
    branches = rh_branches(up, 5 / 3)
    @test length(branches) == 3
    @test issorted(branches; by = branch -> branch.X)
    foreach(branch -> check_shock(branch, up, 5 / 3, 1), branches)
    # The two shocks that cross the Alfven point reverse the tangential field.
    @test map(branch -> sign(branch.down.Bt), branches) == [1, -1, -1]
    @test rankine_hugoniot(up, 5 / 3).X ≈ first(branches).X rtol = 1e-12
end

@testset "A shock can switch a tangential field on" begin
    up = MHDState(1.0, 1.5, 0.0, 0.01, 1.0, 0.0)
    shock = rankine_hugoniot(up, 5 / 3)
    # The flow behind the shock has the Alfven speed, and the energy flux gives the field.
    @test shock.X ≈ 2.25
    @test shock.down.ux ≈ 2 / 3
    @test shock.down.Bt ≈ sqrt(17 / 12)
    @test shock.down.uy ≈ sqrt(17 / 12) / 1.5
    @test shock.down.p ≈ 0.01 + 1.25 - 17 / 24
    check_shock(shock, up, 5 / 3, 1)
    # The gas-dynamic shock has a Mach number whose square is 135.
    @test map(branch -> branch.X, rh_branches(up, 5 / 3)) ≈ [2.25, 360 / 92]
    # A faster flow leaves only the gas-dynamic shock.
    @test only(rh_branches(MHDState(1.0, 3.0, 0.0, 0.01, 1.0, 0.0), 5 / 3)).down.Bt == 0
end

@testset "A slow flow has no shock" begin
    up = MHDState(1.0, 0.5, 0.0, 1.0, 0.0, 0.0)
    shock = rankine_hugoniot(up, 5 / 3)
    @test shock.X == 1
    @test shock.down == up
    @test isempty(rh_branches(up, 5 / 3))
end

@testset "Invalid upstream states are rejected" begin
    state(; ρ = 1, ux = 2, uy = 0, p = 1, Bn = 0, Bt = 1) = MHDState{Float64}(ρ, ux, uy, p, Bn, Bt)
    solve(γ = 5 / 3; μ0 = 1, change...) = () -> rankine_hugoniot(state(; change...), γ; μ0)
    check_inputs(
        "γ must be finite and > 1" => solve(1),
        "γ must be finite and > 1" => solve(Inf),
        "μ0 must be finite and positive" => solve(; μ0 = 0),
        "μ0 must be finite and positive" => solve(; μ0 = Inf),
        "upstream density must be" => solve(; ρ = 0),
        "upstream density must be" => solve(; ρ = Inf),
        "upstream normal velocity must be" => solve(; ux = 0),
        "upstream normal velocity must be" => solve(; ux = Inf),
        "upstream tangential velocity must be" => solve(; uy = NaN),
        "upstream pressure must be" => solve(; p = -1),
        "upstream pressure must be" => solve(; p = Inf),
        "upstream normal magnetic field must be" => solve(; Bn = NaN),
        "upstream tangential magnetic field must be" => solve(; Bt = NaN),
        "upstream density must be" => () -> rh_branches(state(; ρ = 0), 2),
        "nscan must be positive" => () -> rh_branches(state(), 2; nscan = 0),
    )
end
