# HYB-005 (fast/slow MHD limits) + HYB-006 (independent warm dispersion oracle).
#
# HYB-006: the standalone linearized warm Hall-MHD eigenvalue solver
# (test/oracles/hybrid_dispersion_oracle.jl, no production code path) reproduces
# the analytic branches, polarization and group velocity. HYB-005: the oblique
# fast/slow speeds c_{f,s} hold in the oracle and in a PIC run (perpendicular
# fast magnetosonic, the cleanly-excitable fluid-regime mode).

using HybridPlasmaPIC, FFTW, Test, Random, Statistics, LinearAlgebra

include("oracles/hybrid_dispersion_oracle.jl")
using .HybridDispersionOracle

# dominant frequency of a real series via early-window neg→pos zero crossings
function _freq_zerocross(series, dt)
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

@testset "HYB-006 oracle reproduces the analytic branches" begin
    # Parallel cold (B0 ∥ k = x̂): whistler ωW and ion-cyclotron ωIC, exact.
    K = 2.0
    f = dispersion_frequencies((K, 0.0, 0.0), (1.0, 0.0, 0.0); cs = 0.0)
    @test any(z -> isapprox(z, (sqrt(K^4 + 4K^2) + K^2) / 2; rtol = 1e-6), f)
    @test any(z -> isapprox(z, (sqrt(K^4 + 4K^2) - K^2) / 2; rtol = 1e-6), f)
    # Perpendicular (B0 = ẑ ⊥ k = x̂): fast magnetosonic ω = k√(vA²+cs²), exact.
    f = dispersion_frequencies((2.0, 0.0, 0.0), (0.0, 0.0, 1.0); cs = 0.7)
    @test any(z -> isapprox(z, 2.0 * sqrt(1 + 0.7^2); rtol = 1e-6), f)
    # Oblique MHD limit (small K): eigenfrequencies/K → c_slow, |cosθ| (Alfvén), c_fast.
    let K = 0.02, cs = 0.6, θ = π / 4
        speeds = sort(dispersion_frequencies((K, 0.0, 0.0), (cos(θ), 0.0, sin(θ)); cs) ./ K)
        cf, csl = fast_slow_speeds(1.0, cs, θ)
        @test isapprox(speeds[1], csl; rtol = 2e-3)
        @test isapprox(speeds[2], abs(cos(θ)); rtol = 2e-3)
        @test isapprox(speeds[3], cf; rtol = 2e-3)
    end
    # HYB-005: the fast_slow_speeds closed form at low and high β.
    for (cs, θ) in ((0.3, π / 8), (1.0, 3π / 8))
        cf, csl = fast_slow_speeds(1.0, cs, θ)
        sp = sort(dispersion_frequencies((0.01, 0.0, 0.0), (cos(θ), 0.0, sin(θ)); cs) ./ 0.01)
        @test isapprox(sp[end], cf; rtol = 3e-3)
        @test isapprox(sp[1], csl; rtol = 3e-3)
    end
end

@testset "HYB-003 long-wavelength Alfvén limit (kd_i ≪ 1)" begin
    # As K → 0 both parallel branches degenerate to ω = ±k v_A with the Walén
    # relation |δu_⊥/δB_⊥| = 1 (normalized).
    K = 0.01
    f = dispersion_frequencies((K, 0.0, 0.0), (1.0, 0.0, 0.0); cs = 0.0)
    @test length(f) == 2
    @test all(ω -> isapprox(ω / K, 1.0; rtol = 3 * K), f)     # error O(K)
    @test (f[2] - f[1]) / K < 3 * K
    vals, vecs = dispersion_eigen((K, 0.0, 0.0), (1.0, 0.0, 0.0); cs = 0.0)
    for ω in f
        i = argmin(abs.(vals .- ω))
        @test isapprox(abs(vecs[2, i] / vecs[5, i]), 1.0; rtol = 3 * K)
    end
end

@testset "HYB-006 polarization + group velocity" begin
    # Parallel whistler eigenvector: transverse δB is circular, δB_z = ±i δB_y.
    K = 1.0
    vals, vecs = dispersion_eigen((K, 0.0, 0.0), (1.0, 0.0, 0.0); cs = 0.0)
    iw = argmin(abs.(vals .- (sqrt(K^4 + 4K^2) + K^2) / 2))
    by, bz = vecs[5, iw], vecs[6, iw]
    @test abs(by) > 1e-6
    @test isapprox(abs(bz / by), 1.0; rtol = 1e-4)
    @test isapprox(abs(imag(bz / by)), 1.0; atol = 1e-4)
    @test abs(real(bz / by)) < 1e-4
    # non-dispersive perpendicular fast mode: dω/dk = √(vA²+cs²)
    vg = group_velocity(1, (1.0, 0.0, 0.0), 0.02, (0.0, 0.0, 1.0); cs = 0.5)
    @test isapprox(vg, sqrt(1 + 0.5^2); rtol = 1e-3)
    # dispersive parallel ion-cyclotron branch vs its analytic derivative
    ωIC(k) = (sqrt(k^4 + 4k^2) - k^2) / 2
    vg_ic = group_velocity(1, (1.0, 0.0, 0.0), 0.02, (1.0, 0.0, 0.0); cs = 0.0)
    @test isapprox(vg_ic, (ωIC(0.02 + 1e-6) - ωIC(0.02 - 1e-6)) / 2e-6; rtol = 1e-3)
end

@testset "HYB-005 PIC fast magnetosonic matches the fluid limit" begin
    # B0 = ẑ, k = x̂, isothermal electrons (cs² = Te, vA = 1) ⇒ ω = k√(1+Te).
    T = Float64
    Te, n, L, m, nppc, dt, nsteps = 0.5, 64, 2π, 1, 1000, 0.02, 1500
    g = FourierGrid((n,), (T(L),))
    N = nppc * n
    ps = ParticleSet{1,T}(N)
    load_lattice_1d!(ps, 0.0, T(L))
    set_density_weight!(ps, 1.0, g)
    load_quiet_velocities!(ps, MersenneTwister(7), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    st = HybridStepper(g, HybridModel(IsothermalElectrons(T(Te))), CIC(), N)
    fill!(st.fields.B[3], 1.0)
    k = 2π * m / L
    x = [(i - 1) * g.dx[1] for i = 1:n]
    st.fields.B[3] .+= 0.01 .* cos.(k .* x)          # compressional seed
    init!(st, ps)
    s = Float64[]
    for _ = 1:nsteps
        step!(st, ps, dt; NB = 2)
        push!(s, real(mode_amplitude(st.fields.B[3], g, (m,))))
    end
    ωth = k * sqrt(1 + Te)
    @test isapprox(_freq_zerocross(s, dt), ωth; rtol = 0.03)
    fo = dispersion_frequencies((k, 0.0, 0.0), (0.0, 0.0, 1.0); cs = sqrt(Te))
    @test any(z -> isapprox(z, ωth; rtol = 1e-6), fo)
end
