# Run on request: benchmarks.yml with the input `tps_papers`.
using HybridPlasmaPIC: TPSPrepare
using Random: Xoshiro

module TPSPrepareCheckpointTest
include("bootstrap.jl")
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

module TPSPrepareForceTest
using Test
include("force_kernel.jl")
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
