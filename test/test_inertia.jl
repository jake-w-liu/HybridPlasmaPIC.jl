# Finite-electron-mass (electron inertia) in the hybrid Ohm's law: the term is
# (d_e²/n)∂_t J with J = ∇×B, which is divergence-free, so it filters ONLY the
# k-transverse projection of E: Ê_⊥ ← Ê_⊥/(1 + d_e² k²) with Ê_∥ untouched.
# de2=0 recovers the massless hybrid exactly (no-op).

using HybridPlasmaPIC, Test, Random
using HybridPlasmaPIC:
    FourierGrid,
    _inertia_filter!,
    _apply_electron_inertia!,
    HybridModel,
    HybridStepper,
    HybridFields,
    ParticleSet,
    load_uniform!,
    load_maxwellian!,
    set_density_weight!,
    ohms_law!,
    init!,
    step!

@testset "INERTIA-001 scalar transverse multiplier f ← f/(1+d_e²k²) vs analytic" begin
    N, Lx = 32, 2π
    g = FourierGrid((N,), (Lx,))
    xs = [(i - 1) * Lx / N for i = 1:N]
    for (m, de2) in ((2, 0.5), (5, 0.2))
        k = m * (2π / Lx)
        f = _inertia_filter!(sin.(k .* xs), de2, g)        # single Fourier mode ⇒ exact factor
        @test maximum(abs.(f .- sin.(k .* xs) ./ (1 + de2 * k^2))) < 1e-13
    end
    f0 = cos.(2 .* xs) .+ 0.3
    @test maximum(abs.(_inertia_filter!(copy(f0), 0.0, g) .- f0)) < 1e-13 # de2=0 ⇒ identity
    # pure Nyquist mode: the discrete ∇×∇× (Nyquist-zeroed first derivatives) vanishes
    # identically there, so the filter must pass it unchanged
    fny = [cos(π * (i - 1)) for i = 1:N]
    @test maximum(abs.(_inertia_filter!(copy(fny), 1.0, g) .- fny)) < 1e-13
end

@testset "INERTIA-004 1D split: Ex (∥) passes, Ey/Ez (⊥) get exactly 1/(1+d_e²k²)" begin
    # In 1D every mode has k ∥ x̂: Ex (including the longitudinal −Te∇n/n part) must
    # pass unfiltered while Ey, Ez must match the scalar multiplier mode by mode.
    N, Lx, de2 = 64, 4π, 0.7
    g = FourierGrid((N,), (Lx,))
    xs = [(i - 1) * Lx / N for i = 1:N]
    k1 = 2π / Lx
    function runE(d2)
        f = HybridFields{1,Float64}((N,))
        f.n .= 1 .+ 0.2 .* cos.(k1 .* xs)
        f.B[1] .= 1.0
        f.B[2] .= 0.1 .* cos.(3k1 .* xs) .+ 0.05 .* sin.(5k1 .* xs)
        f.B[3] .= 0.1 .* sin.(3k1 .* xs) .- 0.02 .* cos.(7k1 .* xs)
        f.ui[1] .= 0.05 .* sin.(k1 .* xs)
        f.ui[2] .= 0.03
        f.ui[3] .= -0.04 .* cos.(2k1 .* xs)
        ohms_law!(f, HybridModel(IsothermalElectrons(0.5); η = 0.01, de2 = d2), g)
        return deepcopy(f.E)
    end
    E0 = runE(0.0)
    E1 = runE(de2)
    @test maximum(abs.(E1[1] .- E0[1])) < 1e-13
    for c = 2:3
        @test maximum(abs.(E1[c] .- _inertia_filter!(copy(E0[c]), de2, g))) < 1e-13
    end
end

@testset "INERTIA-005 2D oblique k: only the transverse projection is filtered" begin
    # Single oblique mode k = (3,2) with longitudinal amplitude aL (along k̂) and
    # transverse amplitudes aT1 (in-plane ⊥ k̂) and aT2 (ẑ).
    N, L, de2 = 32, 2π, 0.8
    g = FourierGrid((N, N), (L, L))
    kx, ky = 3.0, 2.0
    k2 = kx^2 + ky^2
    kh = (kx, ky) ./ sqrt(k2)
    th = (-kh[2], kh[1])
    aL, aT1, aT2 = 0.9, 0.4, -0.6
    phase = [kx * (i - 1) * L / N + ky * (j - 1) * L / N for i = 1:N, j = 1:N]
    E = (
        (aL * kh[1] + aT1 * th[1]) .* cos.(phase),
        (aL * kh[2] + aT1 * th[2]) .* cos.(phase),
        aT2 .* sin.(phase),
    )
    _apply_electron_inertia!(E, de2, g)
    mult = 1 / (1 + de2 * k2)
    @test maximum(abs, E[1] .- (aL * kh[1] + mult * aT1 * th[1]) .* cos.(phase)) < 1e-13
    @test maximum(abs, E[2] .- (aL * kh[2] + mult * aT1 * th[2]) .* cos.(phase)) < 1e-13
    @test maximum(abs, E[3] .- mult * aT2 .* sin.(phase)) < 1e-13
    # de2=0 vector path is a bitwise no-op
    rng = MersenneTwister(7)
    E2 = ntuple(_ -> randn(rng, N, N), 3)
    E2c = deepcopy(E2)
    _apply_electron_inertia!(E2, 0.0, g)
    @test all(E2[c] == E2c[c] for c = 1:3)
end

@testset "electron inertia remains finite at extreme Float32 grid scales" begin
    N = 8
    tol = 10eps(Float32)
    f = Float32[sinpi(2 * (i - 1) / N) for i = 1:N]
    gsmall = FourierGrid((N,), (Float32(1.0e-37),))
    filtered = _inertia_filter!(copy(f), 1.0f0, gsmall)
    @test all(isfinite, filtered) && maximum(abs, filtered) < tol
    E = (copy(f), copy(f), copy(f))
    _apply_electron_inertia!(E, 1.0f0, gsmall)
    @test all(all(isfinite, E[c]) for c = 1:3)
    @test E[1] ≈ f rtol = tol atol = tol
    @test maximum(abs, E[2]) < tol && maximum(abs, E[3]) < tol

    glarge = FourierGrid((N,), (Float32(1.0e38),))
    filtered = _inertia_filter!(copy(f), floatmax(Float32), glarge)
    @test all(isfinite, filtered)
    @test filtered ≈ f rtol = tol atol = tol
    E = (copy(f), copy(f), copy(f))
    _apply_electron_inertia!(E, floatmax(Float32), glarge)
    @test all(all(isfinite, E[c]) for c = 1:3)
    @test all(isapprox(E[c], f; rtol = tol, atol = tol) for c = 1:3)
end

@testset "INERTIA-002 massless no-op + de2>0 stable, deterministic, distinct" begin
    N, Lx = 64, 12.8
    g = FourierGrid((N,), (Lx,))
    function runit(de2)
        m = HybridModel(IsothermalElectrons(0.5); η = 0.001, de2 = de2)
        st = HybridStepper(g, m, CIC(), 100 * N)
        ps = ParticleSet{1,Float64}(100 * N)
        rng = MersenneTwister(1)
        load_uniform!(ps, rng, (0.0,), (Lx,))
        load_maxwellian!(ps, rng, (0.0, 0.0, 0.0), (1.4, 0.5, 0.5))    # anisotropic (firehose) ions
        set_density_weight!(ps, 1.0, g)
        fill!(st.fields.B[1], 1.0)
        init!(st, ps)
        ok = 0
        for _ = 1:150
            step!(st, ps, 0.02; NB = 2)
            all(isfinite, st.fields.B[2]) || break
            ok += 1
        end
        return (ok, sum(abs2, st.fields.B[2]) + sum(abs2, st.fields.B[3]))
    end
    massless = runit(0.0)
    @test massless[1] == 150
    inertial = runit(0.5)
    @test inertial[1] == 150 && isfinite(inertial[2])       # stable
    @test inertial[2] != massless[2]                        # electron inertia changes the field
    @test runit(0.5)[2] == inertial[2]                      # deterministic
    @test_throws ArgumentError HybridModel(IsothermalElectrons(0.5); de2 = -1.0)
end
