# Linear-wave dispersion: HYB-001 stationarity, HYB-002 ion-acoustic, and
# HYB-003/004 parallel whistler/ion-cyclotron branches, each measured from an
# actual PIC run and compared to the analytic dispersion relation; HYB-007/008
# check energy convergence in Δt and subcycling convergence in NB.
# Stochastic test: fixed seeds + tolerances set well above the measured error
# (FFT bin-resolution limited to ~1-2%; tightens with longer integration).

using HybridPlasmaPIC, FFTW, Test, Random, Statistics, LinearAlgebra

# 1-D cold/warm proton setup with n0=1, uniform B0 and an electron closure
function setup1d(
    n,
    L,
    seed;
    nppc = 400,
    vth = (0.0, 0.0, 0.0),
    Te = 0.0,
    B0 = (0.0, 0.0, 0.0),
    closure = IsothermalElectrons(Float64(Te)),
)
    T = Float64
    g = FourierGrid((n,), (T(L),))
    N = nppc * n
    ps = ParticleSet{1,T}(N)
    load_lattice_1d!(ps, 0.0, T(L))
    set_density_weight!(ps, 1.0, g)
    load_quiet_velocities!(ps, MersenneTwister(seed), (0.0, 0.0, 0.0), vth)
    st = HybridStepper(g, HybridModel(closure), CIC(), N)
    for c = 1:3
        fill!(st.fields.B[c], T(B0[c]))
    end
    return g, ps, st
end

# dominant frequency of a real series via early-window neg→pos zero crossings
function freq_zerocross(series, dt)
    zc = Int[]
    for i = 2:length(series)
        if series[i-1] < 0 && series[i] >= 0
            push!(zc, i)
        end
    end
    length(zc) >= 2 || return NaN
    per = (zc[end] - zc[1]) / (length(zc) - 1) * dt
    return 2π / per
end

# split a complex mode-amplitude series into its dominant +freq and −freq peaks
# (the two parallel branches counter-rotate), with parabolic interpolation
function branch_freqs(s, dt)
    Nt = length(s)
    S = fft(s)
    mag = abs.(S)
    refine(j) = begin
        a = mag[mod(j - 1, Nt)+1]
        b = mag[j+1]
        c = mag[mod(j + 1, Nt)+1]
        d = a - 2b + c
        δ = d != 0 ? 0.5 * (a - c) / d : 0.0
        jr = j + δ
        jj = jr <= Nt / 2 ? jr : jr - Nt
        2π * jj / (Nt * dt)
    end
    bp, mp, bn, mn = 0, -1.0, 0, -1.0
    for j = 1:Nt-1
        jj = j <= Nt ÷ 2 ? j : j - Nt
        ω = 2π * jj / (Nt * dt)
        if ω > 0.05 && mag[j+1] > mp
            mp = mag[j+1]
            bp = j
        end
        if ω < -0.05 && mag[j+1] > mn
            mn = mag[j+1]
            bn = j
        end
    end
    f1 = abs(refine(bp))
    f2 = abs(refine(bn))
    return max(f1, f2), min(f1, f2)
end

@testset "HYB-001 uniform equilibrium stays stationary" begin
    g, ps, st =
        setup1d(32, 2π, 5; nppc = 400, vth = (0.1, 0.1, 0.1), Te = 0.5, B0 = (0.0, 0.0, 1.0))
    init!(st, ps)
    E0 = magnetic_energy(st.fields.B, g)
    for _ = 1:300
        step!(st, ps, 0.05; NB = 4)
    end
    @test all(isfinite, st.fields.B[3])
    @test abs(mean(st.fields.B[3]) - 1.0) < 1e-10          # mean field exactly conserved (curl has no k=0)
    @test abs(magnetic_energy(st.fields.B, g) - E0) / E0 < 0.1
    @test maximum(abs, st.fields.E[1]) < 0.3              # no coherent E, only noise
end

@testset "HYB-002 ion-acoustic ω = k·c_s" begin
    Te, k, dt = 1.0, 1.0, 0.02                           # mode m = 1 on L = 2π
    g, ps, st = setup1d(64, 2π, 1; nppc = 600, Te = Te)  # B0=0 ⇒ electrostatic
    for p = 1:nparticles(ps)
        ps.v[1][p] += 0.005 * sin(k * ps.x[1][p])
    end
    init!(st, ps)
    series = Float64[]
    for _ = 1:700                                        # early linear window (cold IA steepens later)
        step!(st, ps, dt)
        push!(series, real(mode_amplitude(st.fields.n, g, (1,))))
    end
    ω = freq_zerocross(series, dt)
    # measured error is ≈0.05% (the README figure); gate at 0.5% for FFT-numerics margin.
    @test abs(ω - k * sqrt(Te)) / (k * sqrt(Te)) < 0.005
end

@testset "HYB-003/004 parallel whistler + ion-cyclotron" begin
    dt, k = 0.02, 1.0                                    # mode m = 1 on L = 2π
    ωW = (sqrt(k^4 + 4k^2) + k^2) / 2
    ωIC = (sqrt(k^4 + 4k^2) - k^2) / 2
    g, ps, st = setup1d(32, 2π, 2; nppc = 400, B0 = (1.0, 0.0, 0.0))  # B0 ∥ propagation
    x = [(i - 1) * g.dx[1] for i = 1:g.n[1]]
    st.fields.B[2] .= 0.005 .* cos.(k .* x)              # transverse seed: equal R + L
    init!(st, ps)
    s = ComplexF64[]
    for _ = 1:2500
        step!(st, ps, dt; NB = 8)                        # subcycle: whistler CFL
        b2, b3 = mode_amplitude(st.fields.B[2], g, (1,)), mode_amplitude(st.fields.B[3], g, (1,))
        push!(s, b2 + im * b3)
    end
    @test all(isfinite, real.(s))
    hi, lo = branch_freqs(s, dt)
    @test abs(hi - ωW) / ωW < 0.04
    @test abs(lo - ωIC) / ωIC < 0.05
end

@testset "HYB-007 adiabatic energy convergence" begin
    clo = PolytropicElectrons(0.5, 1.0, 5 / 3)        # adiabatic, η=0
    w, bx = (0.1, 0.1, 0.1), (1.0, 0.0, 0.0)
    function max_drift(dt)
        g, ps, st = setup1d(32, 2π, 2; nppc = 300, vth = w, B0 = bx, closure = clo)
        st.fields.B[2] .= 0.05 .* cos.([(i - 1) * g.dx[1] for i = 1:32])
        init!(st, ps)
        Etot() =
            kinetic_energy(ps) +
            magnetic_energy(st.fields.B, g) +
            electron_internal_energy(st.fields.n, clo, g)
        E0 = Etot()
        d = 0.0
        for _ = 1:1200
            step!(st, ps, dt; NB = 4)
            d = max(d, abs(Etot() - E0) / E0)
        end
        return d
    end
    d_coarse = max_drift(0.04)
    d_fine = max_drift(0.01)
    @test d_coarse < 0.15                  # bounded (no secular blow-up)
    @test d_fine < d_coarse                # energy drift decreases with Δt
end

@testset "HYB-008 subcycling convergence (NB = 1,2,4,8)" begin
    # Run the same case at NB = 1,2,4,8; frequencies AND energy budgets must converge
    # as NB increases (Δt_B = Δt_p/NB resolves the whistler). n=16 ⇒ k_max=8,
    # ω_W(k_max)·dt ≈ 1.3 < 2.8, so even NB=1 is whistler-stable.
    function run_nb(NB)
        g, ps, st = setup1d(16, 2π, 2; nppc = 256, B0 = (1.0, 0.0, 0.0))
        st.fields.B[2] .= 0.01 .* cos.([(i - 1) * g.dx[1] for i = 1:16])
        init!(st, ps)
        s = Float64[]
        emax = 0.0
        E0 = magnetic_energy(st.fields.B, g) + kinetic_energy(ps)
        for _ = 1:600
            step!(st, ps, 0.02; NB)
            push!(s, real(mode_amplitude(st.fields.B[2], g, (1,))))
            emax = max(emax, abs(magnetic_energy(st.fields.B, g) + kinetic_energy(ps) - E0) / E0)
        end
        return copy(st.fields.B[2]), freq_zerocross(s, 0.02), emax
    end
    res = Dict(NB => run_nb(NB) for NB in (1, 2, 4, 8))
    bref, ωref, _ = res[8]
    # field shape converges monotonically toward the NB=8 reference
    e1, e2, e4 = (norm(res[NB][1] .- bref) / norm(bref) for NB in (1, 2, 4))
    @test e4 < e2 < e1
    @test e4 < 0.05
    # whistler frequency converges and energy drift stays bounded at every NB
    for NB in (1, 2, 4, 8)
        @test isapprox(res[NB][2], ωref; rtol = 0.05)
        @test res[NB][3] < 0.1
    end
end
