# Phase-12b full electromagnetic 1D PIC (legacy electron/ion count API). Oracles:
#   transverse EM dispersion ω² = ω_pe² + c²k² (<3%); Esirkepov charge
#   conservation (<1e-10); bounded energy; second-order convergence in dt.

using HybridPlasmaPIC, FFTW, Test, Random

function _empic1d_test_electrons(g, N; q = -1.0, m = 1.0)
    ps = ParticleSet{1,Float64}(N; q, m)
    load_lattice_1d!(ps, 0.0, g.L[1])
    set_density_weight!(ps, 1.0, g)
    return ps
end

function _empic1d_test_state(es, e)
    fields = (es.Ex, es.Ey, es.Bz, es.rho_n, es.rho_np1)
    return deepcopy((e.x, e.v, fields, es.time[], es.step[], es.last_dt[], es.last_sub_dt[]))
end

@testset "EMPIC1D validation rejects before mutation" begin
    g = FourierGrid((8,), (2π,))
    es = EMPIC1D(g, 4; n0 = 1.0, c = 5.0, mi = 1836.0)
    @test (es.n0, es.c, es.mi) == (1.0, 5.0, 1836.0)
    for kw in ((n0 = NaN,), (n0 = -1.0,), (c = 0.0,), (mi = 0.0,))
        @test_throws ArgumentError EMPIC1D(g, 4; kw...)
    end
    for (q, m) in ((0.0, 1.0), (-1.0, 2.0))
        bad = _empic1d_test_electrons(g, 8; q, m)
        @test_throws ArgumentError init_empic!(EMPIC1D(g, 8), bad)
    end
    # Invalid electron charge/mass and timesteps reject at step time.
    e = _empic1d_test_electrons(g, 8)
    es = EMPIC1D(g, 8)
    init_empic!(es, e)
    before = _empic1d_test_state(es, e)
    for (q, m, dt) in ((0.0, 1.0, 0.1), (-1.0, 2.0, 0.1), (-1.0, 1.0, NaN), (-1.0, 1.0, -0.1))
        e.q, e.m = q, m
        @test_throws ArgumentError step_empic!(es, e, dt)
        @test isequal(_empic1d_test_state(es, e), before)
    end
    # Superluminal or nonfinite relativistic velocities.
    e = _empic1d_test_electrons(g, 8)
    es = EMPIC1D(g, 8; c = 5.0, relativistic = true)
    init_empic!(es, e)
    for bad_velocity in (5.0, NaN)
        e.v[1][end] = bad_velocity
        before = _empic1d_test_state(es, e)
        @test_throws ArgumentError step_empic!(es, e, 0.01)
        @test isequal(_empic1d_test_state(es, e), before)
    end
    # The ion ParticleSet mass must match the constructor mi (was silently ignored).
    mobile = EMPIC1D(FourierGrid((16,), (2π,)), 100; mobile = true, mi = 100.0, c = 5.0)
    e = ParticleSet{1,Float64}(100; q = -1.0, m = 1.0)
    @test_throws ArgumentError init_empic!(mobile, e, ParticleSet{1,Float64}(100; q = 1.0, m = 1.0))
    # Changed subcycling is validated before mutation.
    e = ParticleSet{1,Float64}(1; q = -1.0, m = 1.0)
    e.x[1] .= 0.0
    e.weight .= 0.0
    es = EMPIC1D(g, 1; n0 = 0.0)
    init_empic!(es, e)
    es.Ex .= 1.0
    step_empic!(es, e, 0.1)
    before = _empic1d_test_state(es, e)
    for (n_sub, dt) in ((0, 0.1), (2, nextfloat(0.0)))
        es.n_sub = n_sub
        @test_throws ArgumentError step_empic!(es, e, dt)
        @test isequal(_empic1d_test_state(es, e), before)
    end
end

# dominant positive-frequency peak of a complex time series (parabolic interp)
function _em_peakfreq(series, dt)
    Nt = length(series)
    S = fft(series)
    mag = abs.(S)
    best = 2
    bm = -1.0
    for j = 2:(Nt÷2)
        mag[j+1] > bm && (bm = mag[j+1]; best = j)
    end
    a = mag[best]
    b = mag[best+1]
    c = mag[best+2]
    d = a - 2b + c
    δ = d != 0 ? 0.5 * (a - c) / d : 0.0
    return 2π * (best + δ) / (Nt * dt)
end

# Cold electrons with a small seeded Ey = A cos(kx) of integer mode m; returns
# (ω_measured, ω_theory). `mobile` and `n_sub` exercise the electron–ion paths.
function _em_dispersion_omega(
    m;
    n = 64,
    L = 2π,
    cc = 5.0,
    n0 = 1.0,
    nppc = 200,
    dt = 0.01,
    Nt = 4000,
    mobile = false,
    mi = 1836.0,
    n_sub = 1,
)
    T = Float64
    g = FourierGrid((n,), (L,))
    N = nppc * n
    e = ParticleSet{1,T}(N; q = -1.0, m = 1.0)
    load_lattice_1d!(e, 0.0, L)
    set_density_weight!(e, n0, g)
    ions = nothing
    if mobile
        ions = ParticleSet{1,T}(N; q = 1.0, m = mi)
        load_lattice_1d!(ions, 0.0, L)
        set_density_weight!(ions, n0, g)
    end
    es = EMPIC1D(g, N; n0 = n0, c = cc, shape = CIC(), mobile = mobile, mi = mi, n_sub = n_sub)
    k = 2π * m / L
    A = 1e-3
    for i = 1:n
        x = (i - 1) * g.dx[1]
        es.Ey[i] = A * cos(k * x)
    end
    init_empic!(es, e, ions)
    series = ComplexF64[]
    for _ = 1:Nt
        step_empic!(es, e, ions, dt)
        push!(series, mode_amplitude(es.Ey, g, (m,)))
    end
    ω = _em_peakfreq(series, dt)
    ωth = sqrt(n0 + cc^2 * k^2)
    return ω, ωth
end

@testset "Phase-12b EM PIC: transverse dispersion ω²=ω_pe²+c²k²" begin
    # Fixed ions at two k values. Heavy mobile ions (mi=1836) cannot respond at
    # the EM frequency; electron subcycling (n_sub=2, ion step 2dt) must agree.
    measured = [_em_dispersion_omega(m) for m in (1, 2)]
    for (ω, ωth) in measured
        @test abs(ω - ωth) / ωth < 0.03
    end
    ω1, ωth = _em_dispersion_omega(1; mobile = true)
    @test abs(ω1 - ωth) / ωth < 0.03
    ω2, _ = _em_dispersion_omega(1; mobile = true, n_sub = 2, dt = 0.02, Nt = 2000)
    @test abs(ω1 - ω2) / ω1 < 0.05
    @info "EM dispersion (ω_measured, ω_theory)" measured mobile = (ω1, ωth) subcycled = ω2
end

@testset "Phase-12b EM PIC: Esirkepov charge conservation" begin
    L = 2π
    g = FourierGrid((48,), (L,))
    N = 100 * 48
    rng = MersenneTwister(7)
    e = ParticleSet{1,Float64}(N; q = -1.0, m = 1.0)
    load_uniform!(e, rng, (0.0,), (L,))
    set_density_weight!(e, 1.0, g)
    for p = 1:N
        e.v[1][p] = 0.5 * randn(rng)
        e.v[2][p] = 0.3 * randn(rng)
        e.v[3][p] = 0.2 * randn(rng)
    end
    es = EMPIC1D(g, N; n0 = 1.0, c = 5.0, shape = CIC())
    for i = 1:48
        es.Ey[i] = 0.01 * sin(2π * (i - 1) * g.dx[1] / L)
    end
    init_empic!(es, e)
    maxres = 0.0
    for _ = 1:20
        step_empic!(es, e, 0.02)
        maxres = max(maxres, charge_conservation_residual(es, 0.02))
    end
    @test maxres < 1e-10
end

@testset "Phase-12b EM PIC: energy bounded" begin
    g = FourierGrid((64,), (2π,))
    N = 200 * 64
    rng = MersenneTwister(3)
    e = _empic1d_test_electrons(g, N)
    for p = 1:N
        e.v[1][p] = 0.05 * randn(rng)
    end
    es = EMPIC1D(g, N; n0 = 1.0, c = 5.0, shape = CIC())
    for i = 1:64
        es.Ey[i] = 1e-3 * cos(2π * (i - 1) * g.dx[1] / g.L[1])
    end
    init_empic!(es, e)
    W0 = em_field_energy(es) + kinetic_energy(e)
    Wmax = W0
    Wmin = W0
    for _ = 1:2000
        step_empic!(es, e, 0.01)
        W = em_field_energy(es) + kinetic_energy(e)
        Wmax = max(Wmax, W)
        Wmin = min(Wmin, W)
    end
    @info "energy bounds" W0 Wmin Wmax
    @test (Wmax - Wmin) / W0 < 0.10
end

@testset "Full e–i PIC: n_sub≥3 ion Jy independent of worki init (no stale read)" begin
    # For n_sub ≥ 3 the substeps before the ion push read es.worki before it is
    # written; the step must seed it from the ions' current positions, so a
    # garbage worki seed must not change the fields.
    g = FourierGrid((32,), (2π,))
    N = 40 * 32
    function run_poisoned(seed_val)
        e = _empic1d_test_electrons(g, N)
        ions = _empic1d_test_electrons(g, N; q = 1.0, m = 1836.0)
        ions.v[2] .= 0.1                        # transverse drift ⇒ nonzero ion Jy
        es = EMPIC1D(g, N; c = 5.0, shape = CIC(), mobile = true, mi = 1836.0, n_sub = 3)
        for i = 1:32
            es.Ey[i] = 1e-3 * cos((i - 1) * g.dx[1])
        end
        init_empic!(es, e, ions)
        fill!(es.worki, seed_val)
        step_empic!(es, e, ions, 0.01)
        return copy(es.Ey)
    end
    @test run_poisoned(0.0) == run_poisoned(1.0e9)
end

@testset "Full e–i PIC: numerical-Cherenkov beam energy bounded (v≈0.9c)" begin
    # A relativistic beam at v≈0.9c over mobile neutralizing ions: the
    # numerical-Cherenkov instability must not run the field energy away.
    cc = 5.0
    g = FourierGrid((64,), (2π,))
    N = 100 * 64
    e = _empic1d_test_electrons(g, N)
    fill!(e.v[1], 0.9 * cc)
    ions = _empic1d_test_electrons(g, N; q = 1.0, m = 1836.0)
    es = EMPIC1D(g, N; c = cc, shape = CIC(), relativistic = true, mobile = true)
    init_empic!(es, e, ions)
    # A neutral quiet start has Ex ≈ 0, so reference the early-time field energy.
    Wmax = Wearly = em_field_energy(es)
    finite = true
    vmax = 0.0
    for s = 1:3000
        step_empic!(es, e, ions, 0.005)
        W = em_field_energy(es)
        finite &= isfinite(W)
        Wmax = max(Wmax, W)
        s == 50 && (Wearly = max(W, eps()))
        vmax = max(vmax, maximum(abs, e.v[1]))
    end
    @info "numerical-Cherenkov field energy" Wearly Wmax ratio = Wmax / Wearly
    @test finite
    @test vmax < cc
    @test Wmax / Wearly < 100.0
end

@testset "Phase-12b EM PIC: relativistic push runs + bounded" begin
    cc = 5.0
    g = FourierGrid((64,), (2π,))
    N = 100 * 64
    rng = MersenneTwister(5)
    e = _empic1d_test_electrons(g, N)
    for p = 1:N
        e.v[1][p] = 0.3 * cc * randn(rng) * 0.1    # mildly relativistic
    end
    es = EMPIC1D(g, N; n0 = 1.0, c = cc, shape = CIC(), relativistic = true)
    for i = 1:64
        es.Ey[i] = 1e-3 * cos(2π * (i - 1) * g.dx[1] / g.L[1])
    end
    init_empic!(es, e)
    W0 = em_field_energy(es) + kinetic_energy(e)
    Wmax = W0
    finite = true
    vmax = 0.0
    for _ = 1:1000
        step_empic!(es, e, 0.01)
        W = em_field_energy(es) + kinetic_energy(e)
        finite &= isfinite(W)
        Wmax = max(Wmax, W)
        vmax = max(vmax, maximum(abs, e.v[1]))
    end
    @test finite
    @test vmax < cc
    @test Wmax / W0 < 2.0
end

@testset "EMPIC1D resizes electron gather buffers when the electron count grows" begin
    T = Float64
    g = FourierGrid((32,), (2π,))
    N = 64
    e = ParticleSet{1,T}(N; q = -1.0, m = 1.0)
    ions = ParticleSet{1,T}(N; q = 1.0, m = 25.0)
    load_lattice!(e, (0.0,), g.L, (N,))
    load_lattice!(ions, (0.0,), g.L, (N,))
    es = EMPIC1D(g, N; mobile = true, mi = 25.0, c = 8.0)
    init_empic!(es, e, ions)
    step_empic!(es, e, ions, 0.005)
    # Grow the electrons (as ionize_mcc! secondaries would); the next step must
    # not DimensionMismatch on stale-sized electron gather/scratch buffers.
    xe = ParticleSet{1,T}(5; q = -1.0, m = 1.0)
    for k = 1:5
        xe.x[1][k] = 0.1k
    end
    HybridPlasmaPIC.append_particles!(e, xe)
    @test HybridPlasmaPIC.nparticles(e) == N + 5
    step_empic!(es, e, ions, 0.005)
    @test isfinite(em_field_energy(es) + kinetic_energy(e))
end

@testset "EMPIC1D-order: step_empic! is 2nd-order in dt" begin
    # Cold Langmuir self-convergence of integer-level Ex (rate ≈2). The first
    # step primes both species' velocities and the seeded Bz (≈1 without it); a
    # leading dt=0 step must not consume the priming. The relativistic prime
    # backs up momentum u=γv (a velocity prime is 1st order under a 0.5c drift).
    # Mobile n_sub≥2 splits the ion drift across substeps (n_sub≥3 kicks first).
    L = 2π
    k = 2π / L
    function ex(nsteps; A = 0.02, mi = 100.0, vd = 0.0, lead_zero = false, kw...)
        local g, e, ions, es
        g = FourierGrid((32,), (L,))
        N = 400 * 32
        e = _empic1d_test_electrons(g, N)
        ions = _empic1d_test_electrons(g, N; q = 1.0, m = mi)
        for p = 1:N
            e.x[1][p] = mod(e.x[1][p] - (A / k) * sin(k * e.x[1][p]), L)
        end
        fill!(e.v[1], vd)
        es = EMPIC1D(g, N; mobile = true, mi, c = 8.0, kw...)
        init_empic!(es, e, ions)
        lead_zero && step_empic!(es, e, ions, 0.0)
        for _ = 1:nsteps
            step_empic!(es, e, ions, 1.0 / nsteps)
        end
        return abs(mode_amplitude(es.Ex, g, (1,)))
    end
    for kw in (
        (lead_zero = false,),
        (lead_zero = true,),
        (vd = 4.0, relativistic = true),
        (A = 0.05, mi = 16.0, n_sub = 2),
        (A = 0.05, mi = 16.0, n_sub = 3),
    )
        v = [ex(nsteps; kw...) for nsteps in (20, 40, 80, 160)]
        @test log2(abs(v[1] - v[2]) / abs(v[2] - v[3])) > 1.6
        @test log2(abs(v[2] - v[3]) / abs(v[3] - v[4])) > 1.6
    end
    # Exact Esirkepov charge conservation per electron substep for mobile n_sub=3.
    g = FourierGrid((32,), (L,))
    e = _empic1d_test_electrons(g, 3200)
    ions = _empic1d_test_electrons(g, 3200; q = 1.0, m = 16.0)
    load_maxwellian!(e, MersenneTwister(2), (0.1, 0.0, 0.0), (0.3, 0.3, 0.3))
    es = EMPIC1D(g, 3200; mobile = true, mi = 16.0, c = 8.0, n_sub = 3)
    init_empic!(es, e, ions)
    cmax = 0.0
    for _ = 1:5
        step_empic!(es, e, ions, 0.02)
        cmax = max(cmax, charge_conservation_residual(es, 0.02 / 3))
    end
    @test cmax < 1e-10
end

include("test_em_energy.jl")
