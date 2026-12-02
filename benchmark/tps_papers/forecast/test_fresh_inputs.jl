#!/usr/bin/env julia
# Integration contract on real nominal histories. Mutate only copies in mktempdir.
using Test
include("project_fresh.jl")

function rebound!(f, path)
    v = TOML.parsefile(path)
    f(v)
    open(io -> TOML.print(io, v; sorted = true), path, "w")
    return digest(read(path))
end

function test_inputs(prep, history, reset, other_history)
    seed = 744
    pin(dir) = digest(read(joinpath(dir, "complete.toml")))
    @testset "Closed fresh seed input and v2 bindings" begin
        mktempdir() do tmp
            initial = joinpath(tmp, "initial")
            project_fresh("initial", seed, pin(history), prep, history, initial)
            ob = forecasts_input(initial, "initial"; fresh_seed = seed)
            t0 = first(OBS_TIMES)
            @test only(keys(ob.snapshots)) == (seed, t0)
            m = make_forecast(ob, seed, t0, 0.35, nothing)
            p = TPSForecast.forecast_state(m, t0)
            @test p.impulse == p.added == 0
            @test TPSForecast.core_minimum(p) == TPSForecast.snapshot_core(m.initial, m.driver)
            @test length(ob.hashes) == 5 && count(startswith("histograms/"), keys(ob.hashes)) == 1
            @test_throws "only" decode_fresh(history, "initial", seed)
            @test_throws "seed 746" decode_fresh(initial, "initial", 746)
            @test_throws "new output directory" project_fresh(
                "initial",
                seed,
                pin(history),
                prep,
                history,
                initial,
            )
            @test_throws "outside the input" project_fresh(
                "initial",
                seed,
                pin(history),
                prep,
                initial,
                joinpath(initial, "nested-test-output"),
            )
            bad = joinpath(tmp, "bad")
            @test_throws "trusted receipt" project_fresh(
                "initial",
                seed,
                pin(reset),
                prep,
                history,
                bad,
            )
            @test !ispath(bad)
            @test_throws "retained history" project_fresh(
                "initial",
                seed,
                pin(reset),
                prep,
                reset,
                bad,
            )
            @test !ispath(bad)
            @test_throws "v2 branch completion" project_fresh(
                "initial",
                seed,
                pin(prep),
                prep,
                prep,
                bad,
            )
            @test !ispath(bad)
            @test_throws "retained history" project_fresh(
                "initial",
                seed,
                pin(other_history),
                prep,
                other_history,
                bad,
            )
            @test !ispath(bad)
            k = fresh_hist(t0)
            receipt(path) = joinpath(path, "complete.toml")
            hist(path, k) = joinpath(path, "histograms", k)
            function rejects(f, message)
                mktempdir(tmp) do path
                    dir = joinpath(path, "copy")
                    cp(initial, dir)
                    f(dir)
                    @test_throws message decode_fresh(dir, "initial", seed)
                end
            end
            rejects("only") do dir
                cp(joinpath(history, "response.toml"), joinpath(dir, "response.toml"))
            end
            future = fresh_hist(OBS_TIMES[2])
            rejects("only") do dir
                cp(hist(history, future), hist(dir, future))
            end
            rejects("only") do dir
                rm(hist(dir, k))
            end
            rejects("SHA-256 mismatch") do dir
                cp(receipt(reset), receipt(dir); force = true)
            end
            rejects("SHA-256 mismatch") do dir
                cp(hist(other_history, k), hist(dir, k); force = true)
            end
            # A coherent digest for a file at the WRONG physical time must also fail.
            rejects("expected native observer") do dir
                cp(hist(history, future), hist(dir, k); force = true)
                rebound!(receipt(dir)) do c
                    c["histogram_sha256"][k] = digest(read(hist(dir, k)))
                end
            end
            for (key, value, message) in (
                ("dt_max", 0.00125, "nominal"),
                ("mode", "reset", "retained"),
                ("nref", 4096, "nominal"),
            )
                rejects(message) do dir
                    sha = rebound!(r -> r[key] = value, joinpath(dir, "run.toml"))
                    rebound!(c -> c["run_sha256"] = sha, receipt(dir))
                end
            end
            rejects("physical constants") do dir
                sha = rebound!(r -> r["physical"]["nu_s_inv"] *= 2, joinpath(dir, "run.toml"))
                rebound!(c -> c["run_sha256"] = sha, receipt(dir))
            end
            rejects("cutoff") do dir
                rebound!(c -> c["checkpoint_sha256"][CUTOFF_KEY] = "0"^64, receipt(dir))
            end
            rejects("regular input file") do dir
                rm(hist(dir, k))
                symlink(hist(history, k), hist(dir, k))
            end
        end
    end
end
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 4 ||
        error("usage: test_fresh_inputs.jl PREPARATION744 HISTORY744 RESET744 HISTORY746")
    test_inputs(ARGS...)
end
