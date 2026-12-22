# Run on request: benchmarks.yml with the input `tps_papers`.
module TPSNonlinearIOChecks
using Test, SHA
include("generate.jl")
include("panels.jl")
@testset "tps_nonlinear source integrity, checkpoint recovery, panel slope" begin
    mktempdir() do path
        write(joinpath(path, "inputs.toml"), "schema=\"damaged\"")
        write(joinpath(path, "inputs.sha256"), repeat("0", 64))
        @test_throws ErrorException load_case(path, "reference")
        out = joinpath(path, "locked_run")
        mkdir(out * ".writer-lock")
        @test_throws Base.IOError run_case(path, out, "reference"; resume = true)
        @test isdir(out * ".writer-lock") && !ispath(out)
        # Reference and half-amplitude use the very same primary arrays. Even a
        # matching history prefix cannot authenticate a transplanted wave state.
        cfg = Dict(
            "case" => "reference",
            "code_sha256" => "code",
            "input_sha256" => "inputs",
            "julia_version" => string(VERSION),
        )
        runfile = joinpath(path, "run.toml")
        write_toml(runfile, cfg)
        run_sha = bytes2hex(open(sha256, runfile))
        cp = (; code_sha = "code", input_sha = "inputs", run_sha, status = "step_limit")
        checkpoint = joinpath(path, "checkpoint.jls")
        serialize(checkpoint, cp)
        id = ("code", "inputs")
        @test resumable_checkpoint(path, "reference", id...) == cp
        cfg["case"] = "half_amplitude"
        write_toml(runfile, cfg)
        @test_throws "different or unbound run" resumable_checkpoint(path, "half_amplitude", id...)
        write_toml(runfile, merge(cfg, Dict("case" => "reference")))
        serialize(checkpoint, merge(cp, (; status = "inadmissible")))
        @test_throws "not a resumable checkpoint" resumable_checkpoint(path, "reference", id...)
        file = joinpath(path, "history.tsv")
        prefix = "step\ttau\n1\t160.12\n100\t160.135\n"
        tail = "125\t160.136\n150\tinterrupted"
        write(file, prefix * tail)
        @test_throws ErrorException restore_history!(file, 100, repeat("f", 64))
        @test read(file, String) == prefix * tail
        restore_history!(file, 100, bytes2hex(sha256(prefix)))
        @test read(file, String) == prefix
        @test read(file * ".interrupted-after-100", String) == tail
        @test_throws ErrorException restore_history!(file, 150, bytes2hex(sha256(prefix)))
    end
    v = collect(-1.0:0.25:1.0)
    @test spline_slopes(3v .+ 2.0, 0.25) ≈ fill(3.0, length(v))
    # For a polynomial zero-mode defect and genuinely complex harmonic
    # coefficients the two rates should be D*6 and 4 Re(sum(conj(E) b)).
    E = [0.5 - im, 0.3im]
    b = [im, 2.0 - im]
    g = v .^ 2 .* transpose(b)
    keep = 3:length(v)-2
    wave, diffusive = endpoint_rates(3 .+ v .^ 3, fill(3.0, length(v)), g, E, 0.25, 0.25, keep)
    @test wave ≈ fill(4real(dot(E, b)), length(keep))
    @test diffusive ≈ fill(1.5, length(keep))
    @test_throws ArgumentError endpoint_rates(v, v, g, E, 0.0, 0.25, 1:4)
end
end

module TPSWorkTableTest
using Test
include("work_table.jl")

@testset "eight supplied-state arms remain distinct from fresh wave runs" begin
    mktempdir() do dir
        cases = (
            :reference,
            :time,
            :grid,
            :harmonics,
            :diffusion2,
            :positive_history,
            :positive_reset,
            :half_amplitude,
        )
        function fixture(k)
            path = mkdir(joinpath(dir, string(k)))
            plan = getproperty(CASES, k)
            digest = bytes2hex(sha256(join(plan[1:2], '/')))
            info = Dict(
                "case" => string(k),
                "code_sha256" => digest,
                "input_sha256" => digest,
                "velocity_nodes" => plan[3],
                "harmonics" => plan[4],
                "dtmax" => plan[5],
                "cfl" => plan[6],
                "start" => 160.1125,
                "corner" => 160.15,
                "stop" => 160.155,
                "D" => plan[7] .* [0.005, 0.003],
                "initial_wave_energy" => plan[8]^2 * 0.012,
            )
            w = k == :positive_reset ? 2e-14 : 4e-7
            st = Dict(
                "status" => "completed",
                "step" => 2,
                "tau" => 160.155,
                "endpoint" => 160.155,
                "additional_work" => w,
                "max_energy_error" => 1e-13,
                "work_difference" => 0.0,
                "code_sha256" => digest,
                "input_sha256" => digest,
            )
            for (file, data) in (("run", info), ("status", st))
                open(io -> TOML.print(io, data), joinpath(path, file * ".toml"), "w")
            end
            write(
                joinpath(path, "history.tsv"),
                "tau\tstep\textra\tadditional_Ehat\twave_energy\twave_exposure\twork\trefwork\tenergy_error\n160.15\t1\t$(w/8)\t0.0\t2e-9\t3e-9\t$(w/8)\t0\t1e-13\n160.155\t2\t$w\t0.0\t3e-9\t5e-9\t$w\t0\t0\n",
            )
            return path
        end
        runs = collect(map(fixture, cases))
        out = joinpath(dir, "work.tsv")
        work_table(reverse(runs), out)
        lines = split.(readlines(out), '\t')
        @test first.(lines[2:end]) == string.(collect(cases))
        @test lines[8][3] == "unresolved" && lines[8][end] == "false"
        @test parse(Float64, lines[2][8]) == 0.875
        bad = joinpath(dir, "bad.tsv")
        @test_throws "duplicate case" work_table([runs[1:7]; runs[1]], bad)
        fresh = fixture(:prepared_history)
        @test_throws "all eight supplied-state" work_table([runs[1:7]; fresh], bad)
        # A reference copied in place of the positive-history arm has the same
        # dimensions, D and seed energy. The actual input recipes differ.
        swapped = joinpath(dir, "copied-reference")
        cp(runs[1], swapped)
        renamed = joinpath(swapped, "run.toml")
        cfg = TOML.parsefile(renamed)
        cfg["case"] = "positive_history"
        open(io -> TOML.print(io, cfg), renamed, "w")
        @test_throws "distinct physical recipes" work_table([runs[1:5]; swapped; runs[7:8]], bad)
        # A below-floor measurement must not disguise a corrupt budget or clock:
        # budget mismatch, nonfinite peak, and a peak below the sampled peak
        # (which would lower the floor and hide an unresolved run).
        for (file, field, value, message) in (
            ("status", "work_difference", 0.1, "invalid work-resolution"),
            ("status", "max_energy_error", NaN, "invalid work-resolution"),
            ("status", "max_energy_error", 0.0, "invalid work-resolution"),
            ("run", "corner", 160.155, "wrong endpoint"),
        )
            path = joinpath(runs[7], file * ".toml")
            original = read(path)
            doc = TOML.parsefile(path)
            doc[field] = value
            open(io -> TOML.print(io, doc), path, "w")
            @test_throws message work_table(runs, bad)
            write(path, original)
        end
        files = joinpath.(runs, "run.toml")
        originals = read.(files)
        for file in files
            cfg = TOML.parsefile(file)
            cfg["initial_wave_energy"] = 0.0
            open(io -> TOML.print(io, cfg), file, "w")
        end
        @test_throws "seed-energy control" work_table(runs, bad)
        write.(files, originals)
        trace = joinpath(runs[7], "history.tsv")
        rows = split.(readlines(trace), '\t')
        rows[2][3] = "NaN"
        write(trace, join(join.(rows, '\t'), '\n') * "\n")
        @test_throws "nonfinite work at source corner" work_table(runs, bad)
        @test !ispath(bad)
    end
end
end
