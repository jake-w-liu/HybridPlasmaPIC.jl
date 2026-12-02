module TPSPreparedWaveTest
using Test
include(joinpath(@__DIR__, "../benchmark/tps_papers/prepared_wave/seed.jl"))
@testset "tps_prepared_wave common phase-space seed and trust boundary" begin
    v = collect(range(-3.0, 3.0; length = 513))
    dv = (last(v) - first(v)) / (length(v) - 1)
    a = exp.(-v .^ 2)
    b = exp.(-2 .* (v .- 0.4) .^ 2)
    n = ComplexF64[3e-8+2e-8im, -4e-8im]
    p = ComplexF64[-2e-7im, 3e-7+9e-8im]
    g, bounds = affine_modes(v, a, b, n, p)
    @test dv * vec(sum(g; dims = 1)) ≈ n atol = 1e-20
    @test dv * vec(transpose(v) * g) ≈ p atol = 1e-20
    @test min(bounds...) >= 0 && g == first(affine_modes(v, b, a, n, p))
    @test maximum(abs, g - first(affine_modes(v, a, a, n, p))) > 1e-8
    phase = 0.83
    paper = conj.(g)
    @test 2real.(g * cis.(phase .* (1:2))) ≈ 2real.(paper * cis.(-phase .* (1:2)))
    @test minimum(a + 2real.(g * cis.(phase .* (1:2)))) >= minimum(bounds)
    @test_throws "all-phase" affine_modes(v, a, b, n .* 1e8, p .* 1e8)
    @test_throws "no common" affine_modes(v, a, zero(b), n, p)
    mktempdir() do path
        f = joinpath(path, "r.toml")
        hash = wsave(f, Dict("branch" => "history"))
        @test wdoc(f, hash)["branch"] == "history"
        open(io -> println(io, "# same decoded metadata, different bytes"), f, "a")
        @test_throws "SHA-256 mismatch" wdoc(f, hash)
        @test_throws "expected history or reset" read_pair(path, hash, "retained")
        @test_throws "refusing output" woutside(joinpath(path, "oops"), path)
    end
end
include(joinpath(@__DIR__, "../benchmark/tps_papers/nonlinear/conditional_integrals.jl"))
@testset "tps_prepared_wave signed full-window conditional work" begin
    c = (; seed_time = 0.0, stop = 1.0, ts = [0.0, 0.25, 1.0], current = [-1.0, -0.75, 0.0])
    # b=t-1, E_c=t; exact collision work -1/6, escape+bath=-1/4.
    t = [-0.5, 0.2, 1.2]
    a = Dict(
        "time" => t,
        "h" => [0.0025],
        "E_collision" => [[x] for x in t],
        "E_escape" => [[0.75] for _ in t],
        "E_bath" => fill(-0.25, 3),
    )
    v = only(conditional_integrals(c, a))
    @test v["collision"] ≈ -1 / 6
    @test v["total"] ≈ -5 / 12
    @test v["endpoint_field"] ≈ 1.5
    @test_throws "do not bracket" conditional_integrals(
        c,
        merge(a, Dict("time" => [0.1, 0.2, 1.2])),
    )
    @test_throws "incorrect mechanical integration clock" conditional_integrals(
        merge(c, (; ts = [-0.25, 0.25, 1.0])),
        a,
    )
    @test_throws "wrong force table" conditional_integrals(
        c,
        merge(a, Dict("E_escape" => [[0.1, 0.2] for _ in t])),
    )
    @test_throws "invalid force steps" conditional_integrals(c, merge(a, Dict("h" => [-0.2])))
end
end

module TPSPreparedWaveWriterTest
using Test
include(joinpath(@__DIR__, "../benchmark/tps_papers/prepared_wave/run.jl"))
@testset "tps_prepared_wave guarded resume path" begin
    mktempdir() do tmp
        pair = mkdir(joinpath(tmp, "pair"))
        alias = joinpath(tmp, "alias")
        symlink(pair, alias)
        for out in (alias, alias * "/", joinpath(alias, "."))
            @test_throws "refusing wave output symlink" prepared_run(
                pair,
                "",
                "history",
                out;
                resume = true,
            )
        end
        @test isempty(readdir(pair))
    end
end
end

module TPSPreparedInventoryContractTest
using Test
include(joinpath(@__DIR__, "../benchmark/tps_papers/nonlinear/work_table.jl"))
@testset "tps_prepared_wave is distinct from the eight supplied-state arms" begin
    mktempdir() do tmp
        plan = (
            :reference,
            :time,
            :grid,
            :harmonics,
            :diffusion2,
            :positive_history,
            :positive_reset,
            :half_amplitude,
        )
        dirs = String[]
        for k in (plan..., :prepared_history)
            dir = mkdir(joinpath(tmp, string(k)))
            push!(dirs, dir)
            p = getproperty(CASES, k)
            extra = k == :positive_reset ? 1e-14 : 1e-7
            for (filename, data) in (
                (
                    "run.toml",
                    Dict(
                        "case" => string(k),
                        "start" => 160.1125,
                        "velocity_nodes" => p[3],
                        "harmonics" => p[4],
                        "dtmax" => p[5],
                        "cfl" => p[6],
                    ),
                ),
                (
                    "status.toml",
                    Dict(
                        "status" => "completed",
                        "tau" => 160.155,
                        "additional_work" => extra,
                        "max_energy_error" => 1e-15,
                        "work_difference" => 0.0,
                    ),
                ),
            )
                open(io -> TOML.print(io, data), joinpath(dir, filename), "w")
            end
            write(
                joinpath(dir, "history.tsv"),
                "tau\textra\tadditional_Ehat\twave_energy\twave_exposure\n160.155\t$extra\t0.0\t1e-16\t1e-7\n",
            )
        end
        out = joinpath(tmp, "fixed.tsv")
        work_table(dirs[1:8], out)
        @test length(readlines(out)) == 9 && occursin("unresolved", read(out, String))
        @test_throws "eight supplied-state" work_table(dirs, joinpath(tmp, "bad.tsv"))
        @test_throws "eight supplied-state" work_table(
            dirs[[1, 2, 3, 4, 5, 6, 7, 9]],
            joinpath(tmp, "swap.tsv"),
        )
    end
end
end
