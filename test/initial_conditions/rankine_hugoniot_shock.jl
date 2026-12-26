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

@testset "Parallel gas at the compression and Alfvén limits in $T" for T in (Float32, Float64)
    γ = T(5 / 3)
    # With zero upstream pressure and no field the compression is exactly
    # (γ+1)/(γ-1). The energy root sits at the outer end of the old scan.
    cold = MHDState{T}(1, 1, 0, 0, 0, 0)
    shock = only(rh_branches(cold, γ))
    @test shock.X ≈ 4 rtol = 2eps(T)
    @test shock.down.p ≈ 3 / 4 rtol = 2eps(T)
    @test rankine_hugoniot(cold, γ).down == shock.down
    check_shock(shock, cold, γ, 1)

    # M_An = 1 with subsonic inflow. The no-shock state used to evaluate 0/0.
    subsonic = MHDState{T}(1, 1, 0, 1, 1, 0)
    left = rankine_hugoniot(subsonic, γ)
    @test left.X == 1 && left.down == subsonic
    @test all(iszero, left.residuals)
    @test isempty(rh_branches(subsonic, γ))

    # The gasdynamic root itself may land on the Alfvén point. With γ = 2
    # and M_s² = 4 the gas compression is 2, exactly M_An² for μ₀ = 2.
    aligned = MHDState{T}(1, 1, 0, 1 / 8, 1, 0)
    transition = only(rh_branches(aligned, 2; μ0 = 2))
    @test transition.X == 2 && transition.down.Bt == 0
    check_shock(transition, aligned, T(2), 2)
end

@testset "Two branches straddling the Alfvén point in $T" for T in (Float32, Float64)
    for Bt in (1e-4, -1e-6)
        up = MHDState{T}(1, 1.5, -0.2, 0.01, 1, Bt)
        branches = rh_branches(up, 5 / 3)
        @test length(branches) == 3
        fast, reversed, gas = branches
        @test fast.X < 2.25 < reversed.X < gas.X
        @test sign(fast.down.Bt) == sign(Bt) == -sign(reversed.down.Bt)
        @test rankine_hugoniot(up, 5 / 3).down == fast.down
        @test rh_branches(up, 5 / 3; nscan = 1) == branches
        # The limiting transverse field at Bt₁ → 0 is the switch-on value.
        @test abs(fast.down.Bt) ≈ sqrt(17 / 12) atol = 2abs(Bt)
        @test abs(reversed.down.Bt) ≈ sqrt(17 / 12) atol = 2abs(Bt)
        foreach(branch -> check_shock(branch, up, T(5 / 3), 1), branches)
    end
    # Scale density by 4, velocities by 2, pressure by 16 and fields by 8
    # with μ₀ = 4. Reference compressions come from bisecting the original
    # energy flux in 256 bits, with separate brackets on each side of 2.25.
    scaled = MHDState{T}(4, 3, -0.4, 0.16, 8, 8e-4)
    roots = rh_branches(scaled, 5 / 3; μ0 = 4)
    reference = [2.2497637426732564, 2.2502363372251084, 3.9130433441859926]
    @test getproperty.(roots, :X) ≈ reference rtol = 4eps(T)
    foreach(branch -> check_shock(branch, scaled, T(5 / 3), 4), roots)
    # If Bt₁² underflows, the two compressions round to the same value but
    # their downstream transverse fields still have opposite signs.
    tiny = MHDState{T}(1, 1.5, 0, 0.01, 1, floatmin(T) * 16)
    small = rh_branches(tiny, 5 / 3)
    @test length(small) == 3
    @test small[1].down.Bt > 1 && small[2].down.Bt < -1
    foreach(branch -> check_shock(branch, tiny, T(5 / 3), 1), small)
    # At M_An = 1 a finite upstream tangential field switches off.
    up = MHDState{T}(1, 1, 0, 1, 1, 0.1)
    off = only(rh_branches(up, 5 / 3))
    @test off.X > 1 && off.down.Bt == 0
    check_shock(off, up, T(5 / 3), 1)
end

@testset "Weak and cold shocks at the edges of the compression scan" begin
    for Bn in (0.0, 2.0)
        up = MHDState(1.0, 1.0, 0.0, 0.0, Bn, 1e-6)
        shock = only(rh_branches(up, 5 / 3))
        @test 4 - 1e-9 < shock.X <= 4
        @test rankine_hugoniot(up, 5 / 3).X == shock.X
        check_shock(shock, up, 5 / 3, 1)
    end
    # For this perpendicular flow v_fast² = γp + 1/4. Only the upstream
    # state with pressure below the threshold admits a compression.
    for direction in (-1, 1)
        up = MHDState(1.0, 1.0, 0.0, 0.45 + direction * 1e-9, 0.0, 0.5)
        shock = rankine_hugoniot(up, 5 / 3)
        if direction < 0
            @test 1 < shock.X < 1 + 1e-7
            @test only(rh_branches(up, 5 / 3)).X == shock.X
            check_shock(shock, up, 5 / 3, 1)
        else
            @test shock.X == 1 && shock.down == up
            @test isempty(rh_branches(up, 5 / 3))
        end
    end
    # The Float32 flux difference vanishes near X = 1.000016 by cancellation.
    # Bisecting the original equations in 256 bits gives just one compression.
    up = MHDState{Float32}(2.082683, 1.1883041, 0.2664557, 2.331662, 3.5462687, 0.13901952)
    γ, μ0 = 1.2507246f0, 1.0742034f0
    for shock in (rankine_hugoniot(up, γ; μ0), only(rh_branches(up, γ; μ0)))
        @test shock.X ≈ 1.009321604048921 rtol = 4eps(Float32)
        check_shock(shock, up, γ, μ0)
    end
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
