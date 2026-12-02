using HybridPlasmaPIC: TPSPrepare
using Random: Xoshiro
using Test

@testset "tps_prepare angular law and conservative pair map" begin
    h = TPSPrepare.HeatTable()
    # Deterministic angular quadrature against the exact heat semigroup, not
    # another inverse table or a saved trajectory. Include both exterior laws.
    for s in (0.0005, 0.002, 0.036, 0.453, 2.23, 19.0, 24.0)
        c = [TPSPrepare.heat_cosine(h, s, (j - 0.5) / 10000) for j = 1:10000]
        @test maximum(abs, c) <= 1
        @test sum(c) / length(c) ≈ exp(-s) atol = 4e-5
        @test sum(x -> (3x * x - 1) / 2, c) / length(c) ≈ exp(-3s) atol = 8e-5
    end
    @test TPSPrepare.heat_cosine(h, 0.0, 0.0) == 1.0
    # Particlewise two-body invariants, including the axial case. Then a full
    # odd-count sweep with Ni > Ne, untouched capacity and no net energy loss.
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
    @test_throws ArgumentError TPSPrepare.collide!(e, e, ne, 100, m, 0.04, h, rng, Int[])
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
    @test_throws ArgumentError P.Driver(zeros(8, 2))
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
    @test_throws ArgumentError P.reset_electrons!(s, d, 312)
    @test_throws ArgumentError P.time_grid(d, 0.0, 1.0, 0.1)
    for t in grid
        r = P.step!(s, d, t, hk, perm)
        @test s.n == round(Int, P.at(d, t).ne * p.nref)
        @test abs(r.current_error) < 1e-12 &&
              abs(r.energy_error) < 1e-12 &&
              r.momentum_error < 1e-11
        if t == zero
            keep = deepcopy(s)
            before = P.observe(s, d)
            fresh = P.reset_electrons!(s, d, 1000)
            after = P.observe(s, d)
            @test before.e.mean3 ≈ after.e.mean3 atol = 1e-13
            @test before.e.covariance ≈ after.e.covariance atol = 1e-13
            @test before.e.counts != after.e.counts
            @test copy(s.rng) == copy(keep.rng) &&
                  s.i == keep.i &&
                  after.i.counts == before.i.counts
            @test fresh.covariance_error < 1e-12
        end
    end
    @test s.ledger.added == 72 && s.ledger.removed == 72 && s.ledger.replaced > 0
    @test sum(P.observe(s, d).e.counts) == s.n
    # Verify raw bin assignments independent of generator searchsortedlast.
    m = P.observe(s, d).e
    @test m.counts == [
        count(x -> m.edges[j] <= x < m.edges[j+1], view(s.e, 3, 1:s.n)) for j in eachindex(m.counts)
    ]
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

module TPSPrepareCheckpointTest
include(joinpath(@__DIR__, "../benchmark/tps_papers/prepare/bootstrap.jl"))
using Test
@testset "tps_prepare restart preserves the actual stream, fails on wrong history or corruption" begin
    d = P.Driver(
        [
            0.0 0.25 0.5
            0.0 0.2 -0.2
            1.0 0.87 1.0
            1.0 1.0 1.0
            0.001 0.002 0.002
            0.01 0.02 0.03
            0.03 0.02 0.01
            0.0001 0.0002 0.0003
        ],
    )
    s = P.initialize(d, P.Parameters(128; escape = 0.8), 746)
    table = P.HeatTable()
    perm = Int[]
    for t in P.time_grid(d, 0.0, 0.25, 0.04)
        P.step!(s, d, t, table, perm)
    end
    mktempdir() do parent
        folder = joinpath(parent, "checkpoint")
        checkpoint(folder, s, d)
        continuation = read_checkpoint(folder, d)
        for t in P.time_grid(d, 0.25, 0.5, 0.04)
            P.step!(s, d, t, table, perm)
            P.step!(continuation, d, t, table, perm)
        end
        @test s.e[:, 1:s.n] == continuation.e[:, 1:continuation.n]
        @test s.i == continuation.i
        @test s.rng == continuation.rng && s.ledger.bath_e == continuation.ledger.bath_e
        past_changed = copy(d.knots)
        past_changed[5, 1] *= 2
        @test_throws ErrorException read_checkpoint(folder, P.Driver(past_changed))
        future_changed = copy(d.knots)
        future_changed[5, end] *= 2
        @test read_checkpoint(folder, P.Driver(future_changed)).t == 0.25
        # One corrupted coordinate, one absent file: no restart from stale or
        # partially materialized numbers. All test artifacts are synthetic.
        open(joinpath(folder, "e.f64le"), "r+") do f
            x = read(f, UInt8)
            seekstart(f)
            write(f, x ⊻ 0x01)
        end
        @test_throws ErrorException read_checkpoint(folder, d)
        rm(joinpath(folder, "checkpoint.toml"))
        @test_throws "No such file" read_checkpoint(folder, d)
        @test_throws ErrorException newdir(joinpath(parent, "forbidden"), parent)
    end
end
@testset "tps_prepare conditional 3V marker bootstrap" begin
    rng = Xoshiro(854)
    a = randn(rng, 3, 8192)
    a[3, :] .= 0.3 .+ 0.6 .* a[1, :] .+ 0.3 .* a[2, :] .+ 0.5 .* (a[3, :] .^ 2 .- 1)
    target = conditioning(a)
    y, err = resample(target, rng)
    mu, C = P.mean_cov(y, size(y, 2))
    @test mu ≈ target.mu atol = 2e-13
    @test C ≈ target.C atol = 2e-13
    @test err < 2e-13 && maximum(abs, y - a) > 1
    @test_throws ErrorException symmetric_power(zeros(3, 3), -0.5)
end
@testset "tps_prepare completion binds a same-seed branch before any histogram is read" begin
    mktempdir() do root
        h, r = [mkdir(joinpath(root, m)) for m in ("history", "reset")]
        for (dir, mode) in ((h, "history"), (r, "reset"))
            puttoml(
                joinpath(dir, "run.toml"),
                Dict("schema" => "tps_prepare_run_v1", "seed" => 744, "mode" => mode),
            )
            puttoml(joinpath(dir, "end.toml"), Dict("v" => mode == "history" ? 0.3 : -0.2))
            complete = Dict{String,Any}(
                "histogram_sha256" => Dict("end.toml" => filehash(joinpath(dir, "end.toml"))),
            )
            @test_throws "No such file" bound_stage(dir)
            publish_complete(dir, complete, filehash(joinpath(dir, "run.toml")))
            run, done = bound_stage(dir; mode)
            @test run["seed"] == 744 && done["run_sha256"] == filehash(joinpath(dir, "run.toml"))
            @test checked_toml(joinpath(dir, "end.toml"), done["histogram_sha256"]["end.toml"])["v"] ==
                  (mode == "history" ? 0.3 : -0.2)
        end
        cp(joinpath(r, "complete.toml"), joinpath(h, "complete.toml"); force = true)
        cp(joinpath(r, "end.toml"), joinpath(h, "end.toml"); force = true)
        @test_throws "SHA-256 mismatch" bound_stage(h; mode = "history")
        @test_throws "unexpected stage mode" bound_stage(r; mode = "history")
        open(io -> println(io, "# metadata only"), joinpath(r, "run.toml"), "a")
        @test_throws "SHA-256 mismatch" bound_stage(r)
        puttoml(joinpath(r, "complete.toml"), Dict("schema" => "tps_prepare_complete_v2"))
        @test_throws KeyError bound_stage(r)
        puttoml(joinpath(r, "complete.toml"), Dict("schema" => "tps_prepare_complete_v1"))
        @test_throws "v2 run-bound completion required" bound_stage(r)
        rm(joinpath(r, "complete.toml"))
        @test_throws "metadata changed" publish_complete(r, Dict{String,Any}(), "wrong")
        @test !isfile(joinpath(r, "complete.toml"))
    end
end
@testset "tps_prepare cutoff trust is explicit across schema versions" begin
    mktempdir() do stage
        state = mkpath(joinpath(stage, "states", "tau_0160.000000"))
        data = Dict("seed" => 744, "nref" => 10, "t" => 160.0)
        puttoml(joinpath(state, "checkpoint.toml"), data)
        digest = filehash(joinpath(state, "checkpoint.toml"))
        puttoml(
            joinpath(stage, "run.toml"),
            Dict(
                "schema" => "tps_prepare_run_v1",
                "mode" => "preparation",
                "seed" => 744,
                "nref" => 10,
                "physical" => Dict("cutoff" => 160.0),
            ),
        )
        puttoml(
            joinpath(stage, "complete.toml"),
            Dict("schema" => "tps_prepare_complete_v1", "end" => 160.0),
        )
        @test_throws "v2 run-bound" cutoff_provenance(state, nothing)
        @test_throws "SHA-256 mismatch" cutoff_provenance(state, "not independently pinned")
        @test cutoff_provenance(state, digest)["origin"] ==
              "historical_v1_independently_pinned_checkpoint"
        rm(joinpath(stage, "complete.toml"))
        receipt =
            Dict{String,Any}("end" => 160.0, "checkpoint_sha256" => Dict(basename(state) => digest))
        publish_complete(stage, receipt, filehash(joinpath(stage, "run.toml")))
        @test cutoff_provenance(state, nothing) ==
              Dict("origin" => "bound_preparation_v2", "checkpoint_sha256" => digest)
        @test_throws "only applies to v1" cutoff_provenance(state, digest)
        open(
            io -> println(io, "# benign decoded value, different bytes"),
            joinpath(state, "checkpoint.toml"),
            "a",
        )
        @test_throws "SHA-256 mismatch" cutoff_provenance(state, nothing)
    end
end
end # module TPSPrepareCheckpointTest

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

module TPSPrepareForceTest
using Test
include(joinpath(@__DIR__, "../benchmark/tps_papers/prepare/force_kernel.jl"))
@testset "tps_prepare conditional 3V non-inertial force" begin
    # Finite-mass streams with a transverse relative velocity: a 1V reduction
    # has the same longitudinal current but a different collision rate.
    e = repeat([1.5, 0.0, 1.0], 1, 12)
    i = repeat([0.0, 0.0, -1.0], 1, 18)
    m, nref, escape = 3.0, 20, 7.0
    ne, ni = 12 / nref, 18 / nref
    den = ne + ni / m
    f = field_expectations(e, i, nref, m, escape, 0.7, -0.2, 24, 9941)
    for (j, h) in enumerate(FORCE_H)
        q = exp(-ni * h * (1 + 1 / m)^2 / (2.5^3))
        due = (m / (1 + m)) * (q - 1) * 2
        dui = -(ne / ni) * due / m
        @test f["E_collision"][j] ≈ (ne * due - ni * dui) / (h * den) atol = 5e-13
        @test f["E_escape"][j] ≈ ne * (exp(-h / (3escape)) - 1) / (h * den) atol = 5e-13
        @test f["E_total"][j] ≈ f["E_collision"][j] + f["E_escape"][j] + (ne * 0.7 + ni * 0.2) / den
    end
    @test maximum(f["ion_pair_se"]) < 1e-14
    # Nonuniform, unequal populations: exact double sum versus random ion
    # quadrature. Reversing every velocity reverses the forces with fixed draws.
    e = [0.0 0.4 0.8 1.0; 0.3 0.2 0.1 0.0; -0.5 0.2 0.7 1.0]
    i = [-0.2 0.0 0.5 -0.5 0.5; 0.1 0.0 0.2 -0.5 0.2; 0.3 -0.2 0.4 -0.6 -0.2]
    nref = 10
    ne = 0.4
    ni = 0.5
    den = ne + ni / m
    f = field_expectations(e, i, nref, m, 0, 0, 0, 8192, 3874)
    g = field_expectations(-e, -i, nref, m, 0, 0, 0, 8192, 3874)
    for (j, h) in enumerate(FORCE_H)
        exact =
            sum(
                begin
                    v = x - y
                    r = sqrt(sum(abs2, v))
                    v[3] * (exp(-ni * h * (1 + 1 / m)^2 / r^3) - 1)
                end for x in eachcol(e), y in eachcol(i)
            ) * ne / (20 * h * den)
        @test abs(f["E_collision"][j] - exact) < 5 * f["ion_pair_se"][j]
    end
    @test f["E_total"] == -g["E_total"] && all(iszero, f["E_escape"])
    @test all(iszero, field_expectations(ones(3, 4), ones(3, 5), 10, m, 0, 0, 0, 2, 1)["E_total"])
    @test_throws ArgumentError field_expectations(e, i, 10, m, 0, 0, 0, 1, 3874)
    rows = [
        Dict(
            "t" => t,
            "E_collision" => fill(max(0, t - 0.4), 3),
            "E_escape" => fill(0.1, 3),
            "E_bath" => -0.3,
            "E_total" => fill(max(0, t - 0.4) - 0.2, 3),
        ) for t in (0.0, 0.4, 1.0)
    ]
    clock = [0.0, 0.3, 1.0]
    b = abs.(clock .- 0.3)
    work = conditional_work(rows, clock, b, (0.1, 0.8))
    # On (0.4,0.8) the integrand is (t-.4)(t-.3); its primitive in q=t-.4 is q^3/3+.05*q^2.
    expected = 0.4^3 / 3 + 0.05 * 0.4^2
    @test work[2]["collision"] ≈ expected
    @test work[2]["total"] ≈ expected - 0.2 * (0.2^2 + 0.5^2) / 2
    @test work[2]["endpoint_field"] ≈ 0.2
    @test_throws ArgumentError conditional_work(rows, clock, b, (0.1, 1.01))
end
end
