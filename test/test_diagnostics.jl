# Phase-6 pressure-tensor / temperature diagnostics, histogram edge cases, and a
# 3D smoke test that exercises the 3D operator and integrator code paths.

using HybridPlasmaPIC, Test, Random, Statistics

@testset "pressure tensor / temperatures (bi-Maxwellian, B = ẑ)" begin
    T = Float64
    n = 16
    L = 2π
    g = FourierGrid((n,), (L,))
    N = 2000 * n
    ps = ParticleSet{1,T}(N)
    load_uniform!(ps, MersenneTwister(1), (0.0,), (L,))
    set_density_weight!(ps, 1.0, g)
    Tx, Ty, Tz = 1.0, 0.5, 0.3                       # m=1 ⇒ vth_c = √T_c
    load_maxwellian!(ps, MersenneTwister(2), (0.0, 0.0, 0.0), (sqrt(Tx), sqrt(Ty), sqrt(Tz)))
    P = ntuple(_ -> zeros(T, n), 6)
    pressure_tensor!(P, ps, g, CIC())
    nb = zeros(T, n)
    density!(nb, ps, g, CIC())
    Tc = temperature_components(P, nb)
    @test isapprox(mean(Tc[1]), Tx; rtol = 0.06)     # T_x = P_xx/n
    @test isapprox(mean(Tc[2]), Ty; rtol = 0.06)
    @test isapprox(mean(Tc[3]), Tz; rtol = 0.06)
    @test all(c -> abs(mean(P[c])) < 0.05, 4:6)       # off-diagonal P_ij ≈ 0
    B = (zeros(T, n), zeros(T, n), ones(T, n))        # B along z
    Tpar, Tperp = temperatures_par_perp(P, nb, B)
    @test isapprox(mean(Tpar), Tz; rtol = 0.06)              # T∥ = T_z
    @test isapprox(mean(Tperp), (Tx + Ty) / 2; rtol = 0.06)  # T⊥ = (T_x+T_y)/2
    for bad in (0.0, -1.0, NaN, Inf)
        @test_throws ArgumentError temperature_components(P, nb; nfloor = bad)
        @test_throws ArgumentError temperatures_par_perp(P, nb, B; nfloor = bad)
    end
end

@testset "pressure tensor exact centered moment and scratch reuse" begin
    T = Float64
    g = FourierGrid((1,), (1.0,))
    # Particles collocated at x = 0 with the given weights and velocity components.
    function at_origin(weight, vx, vy = 0.0, vz = 0.0; m = 1.0)
        local particles = ParticleSet{1,T}(length(vx); m)
        particles.x[1] .= 0.0
        particles.weight .= weight
        particles.v[1] .= vx
        particles.v[2] .= vy
        particles.v[3] .= vz
        return particles
    end
    function moments(particles; kw...)
        local out = ntuple(_ -> zeros(T, 1), 6)
        pressure_tensor!(out, particles, g, NGP(); kw...)
        return map(first, out)
    end

    ps = at_origin(1.0, (-1.0, 3.0), (2.0, 4.0), (5.0, 1.0); m = 2.0)
    P = ntuple(_ -> zeros(T, 1), 6)
    work = Vector{T}(undef, nparticles(ps))
    nbuf = zeros(T, 1)
    mom = ntuple(_ -> zeros(T, 1), 3)
    pressure_tensor!(P, ps, g, NGP(); work, nbuf, mom)
    @test map(p -> p[1], P) == (16.0, 4.0, 16.0, 8.0, -16.0, -8.0)
    @test nbuf[1] == 2.0
    @test map(m -> m[1], mom) == (2.0, 6.0, 6.0)

    # Centering avoids overflow of nearly equal huge velocities.
    offset = 1.0e154
    extreme = at_origin(1.0, (offset, nextfloat(offset)))
    Pextreme = moments(extreme)
    mean_big = (BigFloat(extreme.v[1][1]) + BigFloat(extreme.v[1][2])) / 2
    @test Pextreme[1] == Float64(sum((BigFloat(v) - mean_big)^2 for v in extreme.v[1]))
    @test all(isfinite, Pextreme)

    # Asymmetric scales in the cross moment, at the smallest positive weight.
    tiny = nextfloat(0.0)
    Pasym = moments(at_origin(tiny, (0.0, 1.0e-200), (0.0, 1.0e300)); nfloor = tiny)
    @test Pasym[4] == Float64(BigFloat(tiny) / 2 * BigFloat(1.0e-200) * BigFloat(1.0e300))
    @test Pasym[2] == Float64(BigFloat(tiny) / 2 * BigFloat(1.0e300)^2)
    @test all(isfinite, Pasym)

    # A density floor above the deposited density enters the centering exactly.
    floor4 = 4tiny
    Pfloored = moments(at_origin(tiny, (0.0, 1.0e300); m = 2.0); nfloor = floor4)
    w_big, v_big = BigFloat(tiny), BigFloat(1.0e300)
    @test Pfloored[1] == Float64(2 * (w_big * v_big^2 - (w_big * v_big)^2 / floor4))

    wide = at_origin(
        (1.0e183, 1.0e25),
        (1.0e-285, -1.0e-282),
        (1.0e-289, -1.0e31),
        (1.0e-235, 1.0e293),
    )
    expected_wide = setprecision(BigFloat, 1024) do
        w = BigFloat.(wide.weight)
        u = ntuple(c -> sum(w .* BigFloat.(wide.v[c])) / sum(w), 3)
        map(((1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3))) do (i, j)
            Float64(sum(w .* (BigFloat.(wide.v[i]) .- u[i]) .* (BigFloat.(wide.v[j]) .- u[j])))
        end
    end
    @test moments(wide; nfloor = tiny) == expected_wide

    # Overflowing diagonal terms must not poison cancelling cross terms with NaN.
    a = 1.0e154
    cancelling = at_origin(1.0, (a, -a, a, -a), (a, -a, -a, a))
    @test moments(cancelling; nfloor = tiny) == (Inf, Inf, 0.0, 0.0, 0.0, 0.0)
    separated = at_origin(1.0, (a, 1.0, -a, -1.0, a, -a), (a, 1.0, a, -1.0, -a, -a))
    @test moments(separated; nfloor = tiny) == (Inf, Inf, 0.0, 2.0, 0.0, 0.0)

    for bad in (0.0, -1.0, NaN, Inf)
        P0 = map(copy, P)
        @test_throws ArgumentError pressure_tensor!(P, ps, g, NGP(); nfloor = bad, work, nbuf, mom)
        @test all(isequal(P[c], P0[c]) for c = 1:6)
    end

    pressure_tensor!(P, ps, g, NGP(); work, nbuf, mom)
    @test (@allocated pressure_tensor!(P, ps, g, NGP(); work, nbuf, mom)) <= 128
    @test_throws DimensionMismatch pressure_tensor!(P, ps, g, NGP(); work = work[1:1], nbuf, mom)
    @test_throws DimensionMismatch pressure_tensor!(P, ps, g, NGP(); work, nbuf = zeros(T, 2), mom)
    bad_mom = (zeros(T, 2), zeros(T, 1), zeros(T, 1))
    @test_throws DimensionMismatch pressure_tensor!(P, ps, g, NGP(); work, nbuf, mom = bad_mom)
    bad_P = (zeros(T, 2), P[2], P[3], P[4], P[5], P[6])
    @test_throws DimensionMismatch pressure_tensor!(bad_P, ps, g, NGP(); work, nbuf, mom)

    # Scratch buffers aliasing inputs or outputs are rejected before mutation.
    weights0 = copy(ps.weight)
    P0 = map(copy, P)
    @test_throws ArgumentError pressure_tensor!(P, ps, g, NGP(); work = ps.weight, nbuf, mom)
    @test ps.weight == weights0
    @test all(P[c] == P0[c] for c = 1:6)
    @test_throws ArgumentError pressure_tensor!(P, ps, g, NGP(); work, nbuf = P[1], mom)
    @test all(P[c] == P0[c] for c = 1:6)
end

@testset "3D smoke: operators + integrator" begin
    T = Float64
    nc = (8, 8, 8)
    L = (2π, 2π, 2π)
    g = FourierGrid(nc, L)

    # z-invariant 3D field ⇒ ∂z = 0
    f3 = repeat(reshape(randn(MersenneTwister(1), 8, 8), 8, 8, 1), 1, 1, 8)
    gr = ntuple(_ -> zeros(T, nc...), 3)
    gradient!(gr, f3, g)
    @test maximum(abs, gr[3]) < 1e-12

    # integrator runs a few 3D steps and stays finite
    counts = (16, 16, 16)                            # 4096 = 8 ppc per cell
    N = prod(counts)
    ps = ParticleSet{3,T}(N)
    load_lattice!(ps, (0.0, 0.0, 0.0), L, counts)
    set_density_weight!(ps, 1.0, g)
    load_quiet_velocities!(ps, MersenneTwister(2), (0.0, 0.0, 0.0), (0.1, 0.1, 0.1))
    st = HybridStepper(g, HybridModel(IsothermalElectrons(0.5)), CIC(), N)
    fill!(st.fields.B[3], 1.0)
    init!(st, ps)
    for _ = 1:3
        step!(st, ps, 0.02; NB = 2)
    end
    @test all(isfinite, st.fields.B[3])
    @test abs(mean(st.fields.B[3]) - 1.0) < 1e-10    # mean B_z conserved (curl has no k=0)
end

@testset "histogram edge cases" begin
    # Regression: a single particle (min==max) gave dv=0 ⇒ floor(Int,NaN) crash.
    ps = ParticleSet{1,Float64}(1)
    ps.x[1][1] = 3.0
    ps.v[1][1] = 0.5
    _, h = velocity_histogram(ps, 1; nbins = 8)
    @test sum(h) ≈ ps.weight[1]
    _, _, ph = phase_space_histogram(ps, 1, 1; nx = 4, nv = 4)
    @test sum(ph) ≈ ps.weight[1]
    # Invalid component selectors.
    @test_throws ArgumentError velocity_histogram(ps, 0)
    @test_throws ArgumentError velocity_histogram(ps, 4)
    @test_throws ArgumentError phase_space_histogram(ps, 0, 1)
    @test_throws ArgumentError phase_space_histogram(ps, 2, 1)
    @test_throws ArgumentError phase_space_histogram(ps, 1, 0)
    @test_throws ArgumentError phase_space_histogram(ps, 1, 4)

    # Empty sets need explicit bounds.
    ps0 = ParticleSet{1,Float64}(0)
    @test_throws ArgumentError velocity_histogram(ps0, 1; nbins = 8)
    @test_throws ArgumentError phase_space_histogram(ps0, 1, 1; nx = 4, nv = 4)
    _, h = velocity_histogram(ps0, 1; nbins = 8, vmin = -1.0, vmax = 1.0)
    @test length(h) == 8 && sum(h) == 0.0
    bounds = (xmin = 0.0, xmax = 1.0, vmin = -1.0, vmax = 1.0)
    _, _, ph = phase_space_histogram(ps0, 1, 1; nx = 4, nv = 4, bounds...)
    @test size(ph) == (4, 4) && sum(ph) == 0.0

    # Non-finite velocities, weights, positions and bounds are rejected.
    ps = ParticleSet{1,Float64}(2)
    ps.x[1] .= [0.0, 1.0]
    ps.v[1] .= [0.5, 1.0]
    bad_v, bad_w, bad_x = deepcopy(ps), deepcopy(ps), deepcopy(ps)
    bad_v.v[1][1] = NaN
    bad_w.weight[1] = NaN
    bad_x.x[1][1] = NaN
    @test_throws ArgumentError velocity_histogram(bad_v, 1; nbins = 8)
    @test_throws ArgumentError velocity_histogram(ps, 1; nbins = 8, vmin = NaN)
    @test_throws ArgumentError velocity_histogram(bad_w, 1; nbins = 8)
    @test_throws ArgumentError phase_space_histogram(bad_x, 1, 1; nx = 4, nv = 4)
    nan_bounds = (xmin = NaN, xmax = 1.0)
    @test_throws ArgumentError phase_space_histogram(ps, 1, 1; nx = 4, nv = 4, nan_bounds...)
    @test_throws ArgumentError phase_space_histogram(bad_w, 1, 1; nx = 4, nv = 4)
end
