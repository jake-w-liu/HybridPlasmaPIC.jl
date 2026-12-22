# Preparation of the open box: collisions, sources, budgets and the reset of electrons.
using HybridPlasmaPIC: TPSPrepare
using Random: Xoshiro
using Test

@testset "tps_prepare angular law and conservative pair map" begin
    h = TPSPrepare.HeatTable()
    # Deterministic angular quadrature against the exact heat semigroup.
    # Small-s law (s < 0.002), first table node, truncated-angle interior (0.036),
    # full-angle interior, near the s = 20 table end, s > 20 law.
    for s in (0.0005, 0.002, 0.036, 0.453, 19.0, 24.0)
        c = [TPSPrepare.heat_cosine(h, s, (j - 0.5) / 10000) for j = 1:10000]
        @test maximum(abs, c) <= 1
        @test sum(c) / length(c) ≈ exp(-s) atol = 4e-5
        @test sum(x -> (3x * x - 1) / 2, c) / length(c) ≈ exp(-3s) atol = 8e-5
    end
    @test TPSPrepare.heat_cosine(h, 0.0, 0.0) == 1.0
    # Two-body invariants (incl. axial), then an odd-count Ni > Ne sweep.
    rng = Xoshiro(502)
    for d in ([0.0, 0.0, 1.0], [0.4, -0.3, 0.91], zeros(3))
        e = reshape(copy(d), 3, 1)
        i = zeros(3, 1)
        m = 1836.15267
        TPSPrepare.pair!(e, i, 1, 1, 0.3, m / (1 + m), 1 / (1 + m), h, rng)
        @test vec(e + m * i) ≈ d atol = 1e-14
        @test sum(abs2, e) + m * sum(abs2, i) ≈ sum(abs2, d) atol = 1e-14
    end
    e = randn(rng, 3, 105)
    i = randn(rng, 3, 106) ./ 43
    ne = 101
    m = 1836.15267
    active = view(e, :, 1:ne)
    unused = copy(e[:, ne+1:end])
    invariants() =
        (sum(active; dims = 2) + m * sum(i; dims = 2), sum(abs2, active) + m * sum(abs2, i))
    p0, k0 = invariants()
    TPSPrepare.collide!(e, i, ne, 100, m, 0.04, h, rng, Int[])
    p, k = invariants()
    @test p ≈ p0 atol = 1e-11
    @test k ≈ k0 atol = 1e-11
    @test unused == e[:, ne+1:end]
    @test_throws "aliased species arrays" TPSPrepare.collide!(e, e, ne, 100, m, 0.04, h, rng, Int[])
end

@testset "tps_prepare source statistics, exact budgets and event control" begin
    P = TPSPrepare
    rng = Xoshiro(7012)
    n = 120000
    h = 0.4
    az = 0.15
    dp = 0.7
    dx = 0.3
    v = zeros(3, n)
    q = P.bath!(v, n, rng, h, az, dp, dx, 1 / n)
    mu, C = P.mean_cov(v, n)
    @test mu ≈ [0.0, 0.0, h * az] atol = 0.007
    @test C ≈ [2h*dx 0 0; 0 2h*dx 0; 0 0 2h*dp] atol = 0.009
    @test collect(q[1:3]) ≈ mu atol = 5e-15
    @test q[4] ≈ sum(abs2, v) / (2n) atol = 1e-13
    theta = 1.4
    a = 0.73
    flux = hcat((collect(P.thermal_flux(rng, theta, a)) for _ = 1:50000)...)
    muf, Cf = P.mean_cov(flux, size(flux, 2))
    # Direct z-quadrature of (1-exp(-a|z|))*Maxwellian, independent of sampler.
    nodes = 0.001:0.002:9
    density = @. (1 - exp(-a * nodes)) * exp(-nodes^2 / theta)
    z2 = sum(density .* nodes .^ 2) / sum(density)
    @test maximum(abs, muf) < 0.016
    @test Cf ≈ [theta/2 0 0; 0 theta/2 0; 0 0 z2] atol = 0.022
    @test_throws "invalid times, densities" P.Driver(zeros(8, 2))
    d = P.Driver(
        [
            0.0 0.4 0.8
            0.0 0.2 -0.2
            1.0 0.94 1.0
            1.0 1.0 1.0
            0.01 0.02 0.03
            0.02 0.01 0.02
            0.01 0.02 0.03
            0.00001 0.00002 0.00003
        ],
    )
    p = P.Parameters(1200; escape = 0.3)
    s = P.initialize(d, p, 744)
    original = copy(s.e)
    @test all(abs.(P.moments(s.i, 1200, p.mass).u) .< 1e-14)
    @test s.theta ≈ 1 atol = 2e-14
    @test P.moments(s.i, 1200, p.mass).theta ≈ 0.5 atol = 2e-14
    @test P.initialize(d, p, 746).e != original
    hk = P.HeatTable()
    perm = Int[]
    zero = only(d.zero_times)
    grid = P.time_grid(d, 0.0, 0.8, 0.08; boundaries = [0.4])
    @test zero in grid
    @test any(diff(grid) .< 0.08 - 1e-10)
    @test_throws "falling zero-current event" P.reset_electrons!(s, d, 312)
    @test_throws "invalid integration window" P.time_grid(d, 0.0, 1.0, 0.1)
    for t in grid
        r = P.step!(s, d, t, hk, perm)
        @test s.n == round(Int, P.at(d, t).ne * p.nref)
        @test abs(r.current_error) < 1e-12
        @test abs(r.energy_error) < 1e-12
        @test r.momentum_error < 1e-11
        if t == zero
            keep = deepcopy(s)
            before = P.observe(s, d)
            fresh = P.reset_electrons!(s, d, 1000)
            after = P.observe(s, d)
            @test before.e.mean3 ≈ after.e.mean3 atol = 1e-13
            @test before.e.covariance ≈ after.e.covariance atol = 1e-13
            @test before.e.counts != after.e.counts
            @test s.rng == keep.rng
            @test s.i == keep.i
            @test after.i.counts == before.i.counts
            @test fresh.covariance_error < 1e-12
        end
    end
    @test (s.ledger.added, s.ledger.removed) == (72, 72)
    @test s.ledger.replaced > 0
    @test s.ledger.bath_e[4] > 0
    @test sum(P.observe(s, d).e.counts) == s.n
    # Verify raw bin assignments independent of generator searchsortedlast.
    m = P.observe(s, d).e
    @test m.counts == [
        count(x -> m.edges[j] <= x < m.edges[j+1], view(s.e, 3, 1:s.n)) for j in eachindex(m.counts)
    ]
    # A restart may continue with another future of the driver, but not with another past.
    changed(column) = (knots = copy(d.knots); knots[5, column] *= 2; P.Driver(knots))
    @test P.prefix_sha(changed(3), 0.4) == P.prefix_sha(d, 0.4)
    @test P.prefix_sha(changed(1), 0.4) != P.prefix_sha(d, 0.4)
    @test P.prefix_sha(changed(3), 0.6) != P.prefix_sha(d, 0.6)
    # Zero-drift lab-frame thermal density inflow, independent of current kicks.
    di = P.Driver([0.0 1.0; 0.0 0.0; 0.4 1.0; 1.0 1.0; 0.0 0.0; 0.0 0.0; 0.0 0.0; 0.0 0.0])
    si = P.initialize(di, P.Parameters(50000), 774)
    old = si.n
    delta = P.change_count!(si, 50000)
    added = si.e[:, old+1:si.n]
    ma, Ca = P.mean_cov(added, size(added, 2))
    @test maximum(abs, ma) < 0.013
    @test Ca ≈ [0.5 0 0; 0 0.5 0; 0 0 0.5] atol = 0.022
    @test delta[4] ≈ sum(abs2, added) / (2si.p.nref) atol = 1e-13
end

@testset "tps_prepare collision frequency with unequal species populations" begin
    # Two cold streams: both self-pair rotations are null. For an initial unit
    # relative speed the actual ep sweep has a known dipole and quadrupole
    # moment. Changing density/rate/mass factors would still conserve energy.
    nref, ne, ni, m, dt = 50000, 30001, 40002, 5.0, 0.48
    e = zeros(3, ne)
    e[3, :] .= 1
    i = zeros(3, ni)
    TPSPrepare.collide!(e, i, ne, nref, m, dt, TPSPrepare.HeatTable(), Xoshiro(23391), Int[])
    c = 1 .+ (e[3, :] .- 1) .* ((1 + m) / m)
    s = dt * (ni / nref) * (1 + 1 / m)^2
    @test sum(c) / ne ≈ exp(-s) atol = 0.009
    @test sum(x -> 1.5 * x * x - 0.5, c) / ne ≈ exp(-3s) atol = 0.012
    @test maximum(abs, sum(e[1:2, :]; dims = 2)) / ne < 0.01
    @test count(iszero, view(i, 3, :)) == ni - ne
end
