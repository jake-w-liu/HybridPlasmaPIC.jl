# test_shock_diag.jl — shock diagnostics on small CONSTRUCTED inputs (no sims):
# surface spectrum, transverse coherence, CrossingLogger, NIF boost,
# boundary_reflection_fraction and boundary_energy_flux.

using HybridPlasmaPIC, Test

@testset "shock diagnostics" begin
    T = Float64

    # Bz with a per-column front: downstream Bz=2 on nodes 1:ip(j), upstream B0=1,
    # so shock_surface puts the front at x = ip(j)·dx.
    function set_front!(sh, ip)
        for j = 1:size(sh.Bz, 2), i = 1:size(sh.Bz, 1)
            sh.Bz[i, j] = i <= ip(j) ? 2.0 : 1.0
        end
        return sh
    end

    @testset "surface spectrum peaks at seeded k_y" begin
        nx, ny, Ly, mseed = 16, 32, 8.0, 3
        sh = PerpShock2D(nx, ny, 10.0, Ly; B0 = 1.0)
        ip(j) = nx ÷ 2 + round(Int, 2 * cos(2π * mseed * (j - 1) / ny))
        set_front!(sh, ip)
        spec = shock_surface_spectrum(sh)
        Pnon = copy(spec.Ps)
        Pnon[1] = -Inf                                   # ignore DC
        @test argmax(Pnon) - 1 == mseed
        @test isapprox(spec.ky[mseed+1], 2π * mseed / Ly; rtol = 1e-12)
        @test spec.Ps[1] < 1e-18                         # mean removed
        @test isapprox(spec.xs, T[ip(j) * sh.sbp.dx for j = 1:ny]; atol = 1e-12)
    end

    @testset "transverse coherence of a sinusoid matches cos" begin
        nx, ny, Ly, mseed = 16, 64, 16.0, 4
        sh = PerpShock2D(nx, ny, 10.0, Ly; B0 = 1.0)
        set_front!(sh, j -> nx ÷ 2 + round(Int, 3.0 * cos(2π * mseed * (j - 1) / ny)))
        coh = transverse_coherence(sh)
        @test coh.C[1] ≈ 1.0
        # exact periodic autocorrelation of the actual discrete x_s
        xs, m, _ = shock_surface(sh)
        f = xs .- m
        var0 = sum(abs2, f) / ny
        ref = [sum(f[jx] * f[mod(jx - 1 + lag, ny)+1] for jx = 1:ny) / ny / var0 for lag = 0:ny-1]
        @test all(coh.C[k] ≈ ref[k] for k = 1:ny)
        cosref = T[cos(2π * mseed * coh.dy[k] / Ly) for k = 1:ny]
        @test sum(coh.C .* cosref) / sqrt(sum(abs2, coh.C) * sum(abs2, cosref)) > 0.99
    end

    @testset "CrossingLogger: exact counts, ΔKE, surfaces and input validation" begin
        # flat surface x=5: p1 crosses up then down, p2 never, p3 crosses down once
        ps = ParticleSet{1,T}(3)
        ps.id .= UInt64[10, 20, 30]
        ps.m = 1.0
        logger = CrossingLogger(T)
        function state!(x, vx, vy, vz)
            ps.x[1] .= x
            ps.v[1] .= vx
            ps.v[2] .= vy
            ps.v[3] .= vz
        end
        state!([4.0, 4.0, 6.0], [1.0, 0.0, 0.0], 0.0, 0.0)      # registration
        @test log_crossings!(logger, ps, 5.0) == 0
        @test crossing_count(logger) == 0
        # p1 KE 0.5→2.0 (+1.5), p3 KE 0→4.5 (+4.5)
        state!([6.0, 4.5, 4.0], [2.0, 0.0, 0.0], [0.0, 0.0, 3.0], 0.0)
        @test log_crossings!(logger, ps, 5.0) == 2
        @test crossing_count(logger) == 2
        @test energy_gain(logger) ≈ 1.5 + 4.5
        # p1 crosses back: KE 2.0→0.5 (−1.5)
        state!([4.0, 4.6, 3.5], 0.0, 0.0, [1.0, 0.0, 0.0])
        @test log_crossings!(logger, ps, 5.0) == 1
        @test crossing_count(logger) == 3
        @test energy_gain(logger) ≈ (1.5 + 4.5) + (0.5 - 2.0)

        # per-particle (rippled) surface: only p1 crosses its own surface
        ps2 = ParticleSet{1,T}(2)
        ps2.id .= UInt64[1, 2]
        ps2.m = 1.0
        rlog = CrossingLogger(T)
        surf = [3.0, 7.0]
        ps2.x[1] .= [2.0, 8.0]
        log_crossings!(rlog, ps2, surf)
        ps2.x[1] .= [4.0, 8.0]
        ps2.v[2] .= [2.0, 0.0]                                   # p1 KE 0→2
        @test log_crossings!(rlog, ps2, surf) == 1
        @test crossing_count(rlog) == 1
        @test energy_gain(rlog) ≈ 2.0
        @test_throws DimensionMismatch log_crossings!(CrossingLogger(T), ps2, T[3.0])

        # a rejected NaN surface leaves the logger state usable
        poison = CrossingLogger(T)
        ps2.x[1] .= [2.0, 8.0]
        ps2.v[1] .= [1.0, 0.0]
        ps2.v[2] .= 0.0
        ps2.v[3] .= 0.0
        @test log_crossings!(poison, ps2, 3.0) == 0
        @test_throws ArgumentError log_crossings!(poison, ps2, NaN)
        ps2.x[1] .= [4.0, 8.0]
        ps2.v[2] .= [2.0, 0.0]
        @test log_crossings!(poison, ps2, 3.0) == 1
        @test crossing_count(poison) == 1

        bad_ps = ParticleSet{1,T}(1)
        bad_ps.x[1][1] = NaN
        bad_ps.v[1][1] = 1.0
        bad_ps.v[2][1] = 0.0
        bad_ps.v[3][1] = 0.0
        @test_throws ArgumentError log_crossings!(CrossingLogger(T), bad_ps, 1.0)
    end

    @testset "NIF boost removes the tangential flow" begin
        n_hat = (1.0, 0.0, 0.0)
        u = (-3.0, 1.7, -0.4)
        B = (0.0, 0.0, 1.0)
        Vnif = normal_incidence_frame(u, B, n_hat)
        @test Vnif[1] ≈ 0.0 atol = 1e-14                 # boost is purely tangential
        @test Vnif[2] ≈ 1.7
        @test Vnif[3] ≈ -0.4
        @test u[1] - Vnif[1] ≈ -3.0
        @test hypot(u[2] - Vnif[2], u[3] - Vnif[3]) < 1e-13

        # oblique, non-unit normal: residual flow ∥ nh (cross product ≈ 0)
        nh = (1.0, 1.0, 0.0)
        u2 = (2.0, 0.0, 5.0)
        V2 = normal_incidence_frame(u2, B, nh)
        r = (u2[1] - V2[1], u2[2] - V2[2], u2[3] - V2[3])
        cx = r[2] * nh[3] - r[3] * nh[2]
        cy = r[3] * nh[1] - r[1] * nh[3]
        cz = r[1] * nh[2] - r[2] * nh[1]
        @test hypot(cx, cy, cz) < 1e-13

        @test normal_incidence_frame(u, B, (0.0, 0.0, 0.0)) == (0.0, 0.0, 0.0)   # degenerate normal
        @test_throws ArgumentError normal_incidence_frame((NaN, 1.0, 0.0), B, n_hat)
        @test_throws ArgumentError normal_incidence_frame(u, (Inf, 0.0, 1.0), n_hat)
        @test_throws ArgumentError normal_incidence_frame(u, B, (NaN, 0.0, 0.0))
    end

    @testset "boundary_reflection_fraction matches the count (1D, 2D)" begin
        Lx, ncells = 12.0, 3
        sh = PerpShock(24, Lx; B0 = 1.0)
        dx = sh.s.dx
        edge = Lx - ncells * dx
        ps = ParticleSet{1,T}(6)
        # band [edge, Lx]: 3 in band (v_x: +, +, −), 3 out
        ps.x[1] .= [Lx, Lx - dx, Lx - 2dx, edge - 0.5, 1.0, 5.0]
        ps.v[1] .= [1.0, 2.0, -1.0, 5.0, 1.0, 1.0]
        @test boundary_reflection_fraction(sh, ps; ncells = ncells) ≈ 2 / 3
        ps2 = ParticleSet{1,T}(2)                      # empty band → 0
        ps2.x[1] .= [0.0, 1.0]
        ps2.v[1] .= [1.0, 1.0]
        @test boundary_reflection_fraction(sh, ps2; ncells = ncells) == 0.0
        @test_throws ArgumentError boundary_reflection_fraction(sh, ps; ncells = 0)
        ps_bad = ParticleSet{1,T}(2)
        ps_bad.x[1] .= [NaN, Lx]
        ps_bad.v[1] .= [1.0, -1.0]
        @test_throws ArgumentError boundary_reflection_fraction(sh, ps_bad; ncells = ncells)

        sh2 = PerpShock2D(20, 8, 10.0, 4.0; B0 = 1.0)
        dx2 = sh2.sbp.dx
        p2 = ParticleSet{2,T}(4)
        p2.x[1] .= [10.0, 10.0 - dx2, 10.0 - 2dx2 - 0.1, 2.0]   # first two in band
        p2.x[2] .= 1.0
        p2.v[1] .= [3.0, -1.0, 9.0, 9.0]
        @test boundary_reflection_fraction(sh2, p2; ncells = 2) ≈ 0.5
    end

    @testset "boundary_energy_flux on a hand-set state" begin
        N = 8
        sh = PerpShock(N, 7.0; B0 = 1.0)
        # (node 1 = wall, node N = inflow); results are (inflow, wall)
        sh.Bz[[1, N]] .= (2.0, 1.0)
        sh.Ey[[1, N]] .= (0.5, -3.0)
        sh.n[[1, N]] .= (4.0, 1.0)
        sh.ux[[1, N]] .= (0.0, -3.0)
        sh.uy[[1, N]] .= (0.1, 0.2)
        sh.pe[[1, N]] .= (3.0, 2.0)
        bf = boundary_energy_flux(sh)
        @test bf.magnetic[1] ≈ -3.0 * 1.0                         # S_x = E_y B_z
        @test bf.magnetic[2] ≈ 0.5 * 2.0
        @test bf.kinetic[1] ≈ 0.5 * 1.0 * ((-3.0)^2 + 0.2^2) * (-3.0)   # ½ n|u|² u_x
        @test bf.kinetic[2] ≈ 0.0
        c = sh.γe / (sh.γe - 1)                                   # γe/(γe−1)·pe·u_x
        @test bf.enthalpy[1] ≈ c * 2.0 * (-3.0)
        @test bf.enthalpy[2] ≈ 0.0
        for k = 1:2
            @test bf.total[k] ≈ bf.magnetic[k] + bf.kinetic[k] + bf.enthalpy[k]
        end
    end

    @testset "kinetic-ion energy flux conserves the particle moment" begin
        # H-weighted grid integral == Σ_p w·½|v|²·v_x (CIC partition of unity),
        # including the thermal part a bulk ½n|u|²u_x estimate misses.
        N, Lx, Np = 16, 10.0, 200
        sh = PerpShock(N, Lx; B0 = 1.0)
        ps = ParticleSet{1,T}(Np)
        for p = 1:Np
            ps.x[1][p] = Lx * (p - 0.5) / Np
            ps.v[1][p] = -2.0 + 0.3 * sin(0.7p)
            ps.v[2][p] = 0.4 * cos(0.9p)
            ps.v[3][p] = 0.2 * sin(1.3p)
        end
        ps.weight .= shock_density_weight(1.0, Lx, Np)
        Fe = HybridPlasmaPIC._ion_energy_flux(sh, ps)
        moment = sum(ps.weight[p] * 0.5 * sum(ps.v[c][p]^2 for c = 1:3) * ps.v[1][p] for p = 1:Np)
        @test sum(Fe[i] * sh.s.H[i] for i = 1:N) ≈ moment rtol = 1e-12
        @test all(isfinite, Fe)

        ps_bad = ParticleSet{1,T}(1)
        ps_bad.x[1][1] = Lx
        ps_bad.v[1][1] = 1.0
        ps_bad.v[2][1] = NaN
        ps_bad.v[3][1] = 0.0
        ps_bad.weight[1] = 1.0
        @test_throws ArgumentError boundary_energy_flux(sh; ps = ps_bad)
    end
end
