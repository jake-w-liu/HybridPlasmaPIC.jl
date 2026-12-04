# Sustained-shock fixes: upstream injection (the reservoir no longer depletes),
# the flux-based reflected fraction α (Leroy 1982), the two-state-RH and wall-less
# Leroy runners, the electron energy closure, and a ripple-robust shock_front.

using HybridPlasmaPIC, Test, Random, Statistics

@testset "upstream injection sustains the inflow reservoir" begin
    T = Float64
    N, Lx, nppc, U0, vthi = 256, 80.0, 64, 4.0, 0.5
    Np = nppc * N
    wp = shock_density_weight(1.0, Lx, Np)
    function run(; inject)
        sh = PerpShock(N, T(Lx); Te = 0.25, γe = 5 / 3, η = 0.02, τ = U0, B0 = 1.0)
        ps = ParticleSet{1,T}(Np)
        rng = MersenneTwister(1)
        for p = 1:Np
            ps.x[1][p] = Lx * rand(rng)
            ps.v[1][p] = -U0 + vthi * randn(rng)
            ps.v[2][p] = vthi * randn(rng)
            ps.v[3][p] = vthi * randn(rng)
        end
        ps.weight .= wp
        init_shock!(sh, ps)
        injector =
            inject ?
            ShockInjector(
                MersenneTwister(2);
                n0 = 1.0,
                drift = U0,
                vthi = vthi,
                weight = wp,
                first_id = Np + 1,
            ) : nothing
        for _ = 1:700
            step_shock!(sh, ps, 0.02; NB = 2, injector = injector)
        end
        return mean(sh.n[sh.x.>Lx-15])           # inflow-side density
    end
    @test run(; inject = false) < 0.1             # reservoir drains without injection
    @test 0.8 < run(; inject = true) < 1.25       # injection holds n₁ ≈ 1 at the inflow
end

@testset "reflected_flux_fraction α (flux at front / upstream flux)" begin
    T = Float64
    Vs, V1, xf, win = 2.0, 6.0, 10.0, 3.0
    # one ion at x=11.5 (inside (xf, xf+win)) with weight w and vx = Vs + vrel
    function αset(w, vrel)
        ps = ParticleSet{1,T}(0)
        push!(ps.x[1], 11.5)
        push!(ps.v[1], Vs + vrel)
        push!(ps.v[2], 0.0)
        push!(ps.v[3], 0.0)
        push!(ps.weight, w)
        push!(ps.id, UInt64(1))
        push!(ps.tag, UInt32(0))
        return ps
    end
    α0 = reflected_flux_fraction(αset(0.6, 1.0), xf, Vs, V1; window = win)
    @test α0 ≈ (0.6 * 1.0 / win) / (1.0 * V1)    # exact flux ratio
    @test reflected_flux_fraction(αset(1.0, -1.0), xf, Vs, V1; window = win) == 0.0   # incident only
    @test reflected_flux_fraction(αset(1.2, 1.0), xf, Vs, V1; window = win) ≈ 2 * α0
    @test reflected_flux_fraction(αset(0.6, 1.0), xf, Vs, 2V1; window = win) ≈ α0 / 2
    @test_throws ArgumentError reflected_flux_fraction(αset(0.6, 1.0), xf, Vs, V1; window = 0.0)
end

@testset "run_perp_shock_rh: sustained two-state-RH shock reproduces Leroy structure" begin
    # downstream holds the fluid-RH compression, with an emergent overshoot and a
    # reflected fraction that rises with M_A
    cfg = (β = 1.0, N = 256, nppc = 64, nsteps = 600, Lx = 160.0, t_avg_start = 6.0)
    rs = Dict(MA => run_perp_shock_rh(; MA, seed = 1, cfg...) for MA in (4.0, 6.0, 8.0))
    for (MA, r) in rs
        @test r.nsamples > 0
        @test isapprox(r.M_real, MA; rtol = 0.02)
        @test isapprox(r.compression, r.X_rh; rtol = 0.05)
        @test 1.1 < r.overshoot < 1.9
    end
    @test rs[4.0].reflected_flux < rs[6.0].reflected_flux < rs[8.0].reflected_flux
    @test run_perp_shock_rh(; MA = 6.0, seed = 1, cfg...).compression == rs[6.0].compression  # deterministic
    @test_throws ArgumentError run_perp_shock_rh(; MA = 0.5, cfg...)      # no compressive RH shock
end

@testset "run_perp_shock_leroy: §11.3 wall-less two-ended-flux shock reaches Leroy α" begin
    # no wall, shock-rest frame, inflow at x=Lx / thermal-reservoir outflow at x=0:
    # the reservoir lets the foot develop so α reaches Leroy's band at high Mach.
    # (Fixed-seed determinism is covered by the closure testset's rd == rp.)
    cfg = (β = 1.0, N = 256, nppc = 64, nsteps = 600, Lx = 200.0, t_avg_start = 6.0)
    rs = Dict(MA => run_perp_shock_leroy(; MA, seed = 1, cfg...) for MA in (4.0, 6.0, 8.0))
    for (MA, r) in rs
        @test r.nsamples > 0
        @test r.M_real == MA                                  # exact by construction
        @test isapprox(r.compression, r.X_rh; rtol = 0.05)
        @test 1.2 < r.overshoot < 2.0
    end
    @test rs[4.0].reflected_flux < rs[6.0].reflected_flux < rs[8.0].reflected_flux
    @test rs[8.0].reflected_flux > 0.08          # Leroy regime (wall model < 0.02)
    @test_throws ArgumentError run_perp_shock_leroy(; MA = 0.5, cfg...)
    @test_throws ArgumentError run_perp_shock_leroy(; MA = 6.0, window = 0.0, cfg...)
    @test_throws ArgumentError run_perp_shock_leroy(; MA = 6.0, dt = 0.0, cfg...)
    # whistler-CFL guard: too-large dt at fine dx is rejected; a CFL-correct dt runs
    fine = (MA = 6.0, N = 1024, nppc = 8, nsteps = 10, Lx = 200.0)
    @test_throws ArgumentError run_perp_shock_leroy(; fine..., dt = 0.02)
    @test run_perp_shock_leroy(; fine..., dt = 0.005).nsamples >= 0
end

@testset "electron energy closure (Leroy 1982 eq 6)" begin
    # :energy evolves pe by advection + Ohmic heating (γe-1)ηJy² + compression
    # instead of the polytropic pe = Te·n^γe.
    cfg = (β = 1.0, N = 256, nppc = 32, nsteps = 300, Lx = 200.0, t_avg_start = 2.0, seed = 1)
    rp = run_perp_shock_leroy(; MA = 6.0, closure = :polytropic, cfg...)
    re = run_perp_shock_leroy(; MA = 6.0, closure = :energy, cfg...)
    rd = run_perp_shock_leroy(; MA = 6.0, cfg...)
    # default is :polytropic and byte-identical
    @test rd.compression == rp.compression && rd.overshoot == rp.overshoot
    @test rd.reflected_flux == rp.reflected_flux
    @test isfinite(re.compression) && re.compression > 1
    @test isfinite(re.overshoot) && re.overshoot > 0
    @test re.overshoot != rp.overshoot              # Ohmic heating changes the structure
    @test run_perp_shock_leroy(; MA = 6.0, closure = :energy, cfg...).overshoot == re.overshoot
    @test_throws ArgumentError PerpShock(64, 100.0; closure = :bogus)
    @test_throws ArgumentError run_perp_shock_leroy(; MA = 6.0, closure = :bogus, cfg...)
end

@testset "shock_front is robust to ripples and boundary artifacts" begin
    x = collect(range(0.0, 100.0, length = 200))
    dx = x[2] - x[1]
    # step front at x≈60, a 3-cell ripple, and a near-wall spike
    Bz = [xi < 60 ? 3.0 : 1.0 for xi in x]
    for i = 2:length(x)-1
        Bz[i] += 0.15 * sin(2π * i / 3)
    end
    Bz[5] = 6.0
    xf, w = shock_front(Bz, x)
    @test 57 < xf < 63                             # the macroscopic ramp, not the spike
    @test w > 0
    @test shock_front(Bz, x; smooth = 0)[1] < 20   # the raw gradient picks the spike
    Bzc = [xi < 40 ? 4.0 : 1.0 for xi in x]        # clean front: smoothing-invariant
    @test shock_front(Bzc, x)[1] ≈ shock_front(Bzc, x; smooth = 0)[1] atol = 2dx
end
