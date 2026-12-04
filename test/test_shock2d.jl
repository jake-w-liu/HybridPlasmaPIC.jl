# Phase-11 2D perpendicular shock. Robust checks (noise-averaged): the y-averaged
# profile reduces to the 1D shock (flux freezing, supercritical compression), and
# a y-perturbed run develops a coherent transverse ripple absent from the
# y-uniform run. Per-column x_s(y) (shock_surface) is noise-limited at this
# resolution, so only its finiteness is asserted.

using HybridPlasmaPIC, Test, Random, Statistics

function setup2d(nx, ny, Lx, Ly, U0; nppc = 32, vthi = 0.35, seed = 1, ripple = 0.0)
    T = Float64
    sh = PerpShock2D(nx, ny, T(Lx), T(Ly); Te = 0.125, γe = 5 / 3, η = 0.02, τ = U0, B0 = 1.0)
    Np = nppc * nx * ny
    ps = ParticleSet{2,T}(Np)
    rng = MersenneTwister(seed)
    for p = 1:Np
        ps.x[1][p] = Lx * rand(rng)
        ps.x[2][p] = Ly * rand(rng)
        ux = -U0 * (1 + ripple * cos(2π * ps.x[2][p] / Ly))   # y-dependent inflow seeds rippling
        ps.v[1][p] = ux + vthi * randn(rng)
        ps.v[2][p] = vthi * randn(rng)
        ps.v[3][p] = vthi * randn(rng)
    end
    ps.weight .= shock2d_density_weight(1.0, Lx, Ly, Np)
    init_shock2d!(sh, ps)
    return sh, ps
end

# coherent m_y Fourier amplitude of the downstream-averaged Bz(y) — isolates a
# seeded ripple (cos 2πy/Ly = m_y=1) from incoherent particle noise
function ripple_mode(sh, xlo, xhi, m)
    rows = findall((sh.x .> xlo) .& (sh.x .< xhi))
    acc = 0.0 + 0.0im
    for j = 1:sh.ny
        acc += mean(@view sh.Bz[rows, j]) * cis(-2π * m * (j - 1) / sh.ny)
    end
    return abs(acc) / sh.ny
end

@testset "PerpShock2D validation, moments and resistivity" begin
    T = Float64
    sh = PerpShock2D(8, 4, T(1.0), T(1.0))
    ps = ParticleSet{2,T}(2)
    ps.x[1] .= (T(0.25), T(0.75))
    ps.x[2] .= (T(0.10), T(0.80))
    ps.v[1] .= (T(-0.1), T(-0.2))
    ps.v[2] .= (T(0.05), T(0.06))
    ps.v[3] .= (T(0.0), T(0.0))
    ps.weight .= shock2d_density_weight(T(1.0), T(1.0), T(1.0), nparticles(ps))
    init_shock2d!(sh, ps)
    snapshot = deepcopy((ps.x, ps.v, sh.Bz, sh.n))
    # Invalid timestep and subcycle counts are rejected before any mutation.
    for (dt, NB) in ((0.1, 0), (NaN, 1), (-0.1, 1))
        @test_throws ArgumentError step_shock2d!(sh, ps, dt; NB)
    end
    @test (ps.x, ps.v, sh.Bz, sh.n) == snapshot

    @test_throws ArgumentError PerpShock2D(8, 4, 1.0, 0.0)
    for kw in ((; Te = -0.1), (; γe = 1.0), (; η = NaN), (; η = -0.1))
        @test_throws ArgumentError PerpShock2D(8, 4, 1.0, 1.0; kw...)
    end
    @test_throws ArgumentError shock2d_density_weight(1.0, 1.0, 1.0, 0)

    # The moment velocity floor compares against density units.
    sh = PerpShock2D(3, 4, T(1.0), T(1.0); nfloor = T(0.2))
    ps = ParticleSet{2,T}(1)
    ps.x[1][1] = T(0.5)
    ps.x[2][1] = T(0.0)
    ps.v[1][1] = T(1.0)
    ps.weight[1] = T(0.03)
    deposit_moments2d!(sh, ps)
    @test sh.n[2, 1] > sh.nfloor
    @test sh.ux[2, 1] ≈ 1.0

    # Resistivity diffuses a transverse Bz mode: ∂t Bz = η ∂²y Bz = -η sin(y).
    η = 0.1
    sh = PerpShock2D(5, 16, 1.0, 2π; η, τ = 0.0, B0 = 0.0, Te = 0.0)
    for j = 1:sh.ny, i = 1:sh.nx
        sh.Bz[i, j] = sin(sh.y[j])
        sh.n[i, j] = 1.0
    end
    K = zeros(size(sh.Bz))
    HybridPlasmaPIC._bz_rhs2d!(K, sh.Bz, sh)
    expected = [-η * sin(sh.y[j]) for i = 1:sh.nx, j = 1:sh.ny]
    @test maximum(abs, K .- expected) < 1e-12
end

@testset "PerpShock2D transverse FFT workspace" begin
    sh = PerpShock2D(9, 8, 1.0, 2π)
    @test sh.ywork isa FourierDerivYWorkspace
    compute_E2d!(sh)
    @test (@allocated compute_E2d!(sh)) == 0
end

@testset "Phase-11 2D perpendicular shock" begin
    nx, ny, Lx, Ly, U0 = 160, 8, 120.0, 12.0, 3.0
    function run2d(ripple)   # names distinct from the testset's `sh` (closure scope)
        run_sh, run_ps = setup2d(nx, ny, Lx, Ly, U0; nppc = 32, seed = 1, ripple)
        for _ = 1:700
            step_shock2d!(run_sh, run_ps, 0.02; NB = 2)
        end
        @test all(isfinite, run_sh.Bz)
        return run_sh
    end

    # y-uniform load → reduces to the 1D shock on the y-averaged profile
    sh = run2d(0.0)
    # downstream plateau between the wall buffer and the shock ramp
    dmask = (sh.x .> 2.0) .& (sh.x .< 14.0)
    n2 = mean(vec(mean(sh.n; dims = 2))[dmask])
    bz2 = mean(vec(mean(sh.Bz; dims = 2))[dmask])
    @test 2.0 < n2 < 4.0                          # supercritical compression
    @test abs(bz2 / n2 - 1) < 0.05                # frozen-in Bz2/Bz1 = n2/n1 (B0 = 1)
    m1_uniform = ripple_mode(sh, 2.0, 14.0, 1)

    # y-perturbed load → a coherent m_y=1 ripple in the downstream compression
    sh2 = run2d(0.2)
    @test ripple_mode(sh2, 2.0, 14.0, 1) > 2 * m1_uniform

    # shock_surface returns a finite front for every transverse column
    xs, mxs, σs = shock_surface(sh)
    @test all(isfinite, xs) && 0 < mxs < Lx
end
