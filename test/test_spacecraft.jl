using HybridPlasmaPIC, Test, LinearAlgebra

@testset "spacecraft / shock-frame diagnostics" begin

    @testset "gather_at: linear field a + b*x" begin
        n = 64
        g = FourierGrid((n,), (10.0,))
        dx = g.dx[1]
        a, b = 1.3, 0.7
        xnodes = [(i - 1) * dx for i = 1:n]
        field = a .+ b .* xnodes
        # Interior points (away from the periodic wrap at the right edge) must
        # recover a + b*xpos to roundoff.
        for xpos in range(0.0, stop = (n - 2) * dx, length = 7)
            @test gather_at(field, g, xpos) ≈ a + b * xpos atol = 1e-12
        end
        @test gather_at(field, g, xnodes[10]) ≈ field[10] atol = 1e-12   # exactly on a node
        # Periodic wrap: past the last node, and at negative positions, node n blends
        # with node 1.
        @test gather_at(field, g, (n - 0.5) * dx) ≈ 0.5 * (field[n] + field[1]) atol = 1e-12
        @test gather_at(field, g, -0.5 * dx) ≈ 0.5 * (field[n] + field[1]) atol = 1e-12
        @test_throws DimensionMismatch gather_at(Float64[], g, 0.0)
        @test_throws DimensionMismatch gather_at(field[1:end-1], g, 0.0)
        @test_throws ArgumentError gather_at(field, g, NaN)
        @test_throws ArgumentError gather_at(field, g, Inf)
    end

    @testset "SyntheticProbe: sample! and advance!" begin
        n = 50
        g = FourierGrid((n,), (5.0,))
        a, b = 2.0, -0.4
        field = a .+ b .* [(i - 1) * g.dx[1] for i = 1:n]

        x0 = 1.234
        probe = SyntheticProbe(x0)
        @test probe.x == x0
        @test sample!(probe, field, g, 0.0) ≈ a + b * x0 atol = 1e-12
        @test probe.t == [0.0]
        @test probe.val ≈ [a + b * x0] atol = 1e-12

        # Moving probe: advance then sample again.
        vx, dt = 0.5, 0.1
        @test advance!(probe, vx, dt) ≈ x0 + vx * dt
        @test probe.x ≈ x0 + vx * dt
        sample!(probe, field, g, dt)
        @test length(probe.t) == 2
        @test probe.t[2] ≈ dt
        @test probe.val[2] ≈ a + b * (x0 + vx * dt) atol = 1e-12

        @test_throws DimensionMismatch sample!(probe, field[1:end-1], g, 2dt)
        @test_throws ArgumentError SyntheticProbe(NaN)
        @test_throws ArgumentError sample!(probe, field, g, NaN)
        @test_throws ArgumentError advance!(probe, Inf, dt)
        @test_throws ArgumentError advance!(probe, vx, Inf)
    end

    @testset "shock_frame" begin
        @test shock_frame(3.0, 1.0) == 2.0
        @test shock_frame(-1.0, 2.0) == -3.0
        @test shock_frame(5.0f0, 2.0f0) === 3.0f0
    end

    @testset "dehoffmann_teller_velocity: residual flow ∥ B" begin
        # u with a genuine perpendicular component relative to B.
        for (u, B) in [((1.0, 2.0, -0.5), (0.0, 0.0, 3.0)), ((-0.3, 0.4, 2.0), (2.0, -1.0, 0.5))]
            V = dehoffmann_teller_velocity(u, B)
            # (u - V_HT) must be parallel to B  ⇒  (u - V_HT) × B ≈ 0
            @test norm(cross(collect(u .- V), collect(B))) < 1e-12
            # V_HT itself is perpendicular to B (it is the ⊥ part of u).
            @test abs(dot(collect(V), collect(B))) < 1e-12
        end
        # If u is already parallel to B, V_HT = 0 (no perpendicular flow).
        @test norm(dehoffmann_teller_velocity((2.0, 2.0, 2.0), (1.0, 1.0, 1.0))) < 1e-12
        # Degenerate B = 0 ⇒ zero (undefined frame, handled gracefully).
        @test dehoffmann_teller_velocity((1.0, 2.0, 3.0), (0.0, 0.0, 0.0)) == (0.0, 0.0, 0.0)
        @test_throws ArgumentError dehoffmann_teller_velocity((NaN, 2.0, 3.0), (1.0, 0.0, 0.0))
        @test_throws ArgumentError dehoffmann_teller_velocity((1.0, 2.0, 3.0), (1.0, Inf, 0.0))
    end

    @testset "classify_reflected: hand-built set" begin
        # Convention: upstream at +x, shock at x_shock moving +x at Vs.
        x_shock = 5.0
        Vs = 1.0
        ps = ParticleSet{1,Float64}(5)
        #            x      vx      expected reflected?
        # 1: upstream, vx-Vs > 0 (vx=3 > 1)            → reflected
        # 2: upstream, vx-Vs < 0 (vx=0.5 < 1)          → not (still moving downstream in frame)
        # 3: downstream (x<x_shock), vx-Vs > 0         → not (not upstream of shock)
        # 4: upstream, vx-Vs = 0 exactly (vx=1)        → not (strict >)
        # 5: upstream, large +vx                       → reflected
        ps.x[1] .= [6.0, 7.0, 2.0, 8.0, 9.0]
        ps.v[1] .= [3.0, 0.5, 3.0, 1.0, 4.0]
        @test classify_reflected(ps, x_shock, Vs) == [true, false, false, false, true]
        @test_throws ArgumentError classify_reflected(ps, NaN, Vs)
        @test_throws ArgumentError classify_reflected(ps, x_shock, Inf)
        ps_bad = ParticleSet{1,Float64}(1)
        ps_bad.x[1][1] = NaN
        ps_bad.v[1][1] = 1.0
        @test_throws ArgumentError classify_reflected(ps_bad, x_shock, Vs)
    end

end
