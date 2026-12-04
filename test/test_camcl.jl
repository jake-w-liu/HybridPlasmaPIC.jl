# test_camcl.jl — CAM-CL hybrid integrator (Matthews 1994) verification:
# validation before mutation, workspace resizing, and analytic dispersion
# (ion-acoustic ω = k·√Te, cross-checked against step!; parallel whistler and
# ion-cyclotron branches). Invalid dt for CAM-CL is covered in test_variable_steps.jl.

using HybridPlasmaPIC, FFTW, Test, Random, Statistics, LinearAlgebra

# dominant frequency of a real series via early-window neg→pos zero crossings
function camcl_freq_zerocross(series, dt)
    zc = [i for i = 2:length(series) if series[i-1] < 0 && series[i] >= 0]
    length(zc) >= 2 || return NaN
    per = (zc[end] - zc[1]) / (length(zc) - 1) * dt
    return 2π / per
end

# split a complex mode-amplitude series into its dominant +/− freq peaks
function camcl_branch_freqs(s, dt)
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
    bp = 0
    mp = -1.0
    bn = 0
    mn = -1.0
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

# Cold quiet-start protons on a periodic 1-D lattice of length 2π, seeded with
# δv = amp·sin(x) (mode 1, k = 1).
function camcl_setup(; n = 64, nppc = 600, seed = 1, amp = 0.005)
    g = FourierGrid((n,), (2π,))
    ps = ParticleSet{1,Float64}(nppc * n)
    load_lattice_1d!(ps, 0.0, 2π)
    set_density_weight!(ps, 1.0, g)
    load_quiet_velocities!(ps, MersenneTwister(seed), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    iszero(amp) || (ps.v[1] .+= amp .* sin.(ps.x[1]))
    return g, ps
end

@testset "CAM-CL validates subcycles and species before mutation" begin
    g = FourierGrid((4,), (2π,))
    ps = ParticleSet{1,Float64}(4)
    load_lattice_1d!(ps, 0.0, 2π)
    set_density_weight!(ps, 1.0, g)
    st = CAMCLStepper(g, HybridModel(IsothermalElectrons(0.0)), NGP(), nparticles(ps))
    fill!(st.fields.B[3], 1.0)
    init_camcl!(st, ps)
    state() = deepcopy((ps.x, ps.v, st.fields.B, st.Ep, st.Bp, st.time[], st.step[]))
    before = state()
    @test_throws ArgumentError step_camcl!(st, ps, 0.1; NB = 1)  # CAM-CL requires NB ≥ 2
    @test isequal(state(), before)
    ps.m = 0.0
    @test_throws ArgumentError step_camcl!(st, ps, 0.1; NB = 2)
    @test isequal(state(), before)
end

@testset "step_camcl! resizes particle workspaces after particle count changes" begin
    g = FourierGrid((8,), (1.0,))
    ps = ParticleSet{1,Float64}(4)
    ps.x[1] .= [0.2, 0.4, 0.6, 0.8]
    ps.weight .= 1 / 8
    st = CAMCLStepper(g, HybridModel(IsothermalElectrons(0.0)), CIC(), nparticles(ps))
    st.fields.B[1] .= 1.0
    init_camcl!(st, ps)

    ps.x[1][1] = -0.1
    ps.x[1][2] = 1.1
    @test apply_absorbing!(ps, (0.0,), (1.0,)) == 2
    @test step_camcl!(st, ps, 0.01) === st
    @test length(st.Ep[1]) == length(st.work) == nparticles(ps)
end

@testset "CAM-CL ion-acoustic ω = k·√Te and agreement with step!" begin
    # B0 = 0, isothermal Te, k = 1: analytic ω = √Te.
    Te = 1.0
    dt = 0.02
    integrators = ((HybridStepper, init!, step!), (CAMCLStepper, init_camcl!, step_camcl!))
    ω_step, ω_camcl = map(integrators) do (ctor, initialize!, advance!)
        g, ps = camcl_setup()
        st = ctor(g, HybridModel(IsothermalElectrons(Te)), CIC(), nparticles(ps))
        initialize!(st, ps)
        series = Float64[]
        for _ = 1:700
            advance!(st, ps, dt)
            push!(series, real(mode_amplitude(st.fields.n, g, (1,))))
        end
        @test all(isfinite, series)
        camcl_freq_zerocross(series, dt)
    end
    rel = abs(ω_camcl - sqrt(Te)) / sqrt(Te)
    rel_diff = abs(ω_camcl - ω_step) / ω_step
    @info "CAM-CL ion-acoustic" ω_camcl ω_step ω_analytic = sqrt(Te) rel rel_diff
    @test rel < 0.04
    @test rel_diff < 0.05
end

@testset "CAM-CL parallel whistler + ion-cyclotron" begin
    dt = 0.02
    k = 1.0
    ωW = (sqrt(k^4 + 4k^2) + k^2) / 2
    ωIC = (sqrt(k^4 + 4k^2) - k^2) / 2
    g, ps = camcl_setup(; n = 32, nppc = 400, seed = 2, amp = 0.0)
    st = CAMCLStepper(g, HybridModel(IsothermalElectrons(0.0)), CIC(), nparticles(ps))
    fill!(st.fields.B[1], 1.0)                  # B0 ∥ propagation
    x = [(i - 1) * g.dx[1] for i = 1:g.n[1]]
    st.fields.B[2] .= 0.005 .* cos.(k .* x)     # transverse seed: equal R + L
    init_camcl!(st, ps)
    mode(c) = mode_amplitude(st.fields.B[c], g, (1,))
    s = ComplexF64[]
    for _ = 1:2500
        step_camcl!(st, ps, dt; NB = 24)        # cyclic-leapfrog whistler CFL (tighter than RK4)
        push!(s, mode(2) + im * mode(3))
    end
    @test all(isfinite, real.(s))
    hi, lo = camcl_branch_freqs(s, dt)
    @info "CAM-CL parallel branches" whistler = hi ωW ion_cyclotron = lo ωIC
    @test abs(hi - ωW) / ωW < 0.06
    @test abs(lo - ωIC) / ωIC < 0.07
end
