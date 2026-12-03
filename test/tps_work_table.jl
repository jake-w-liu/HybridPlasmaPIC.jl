module TPSWorkTableTest
using Test
include(joinpath(@__DIR__, "../benchmark/tps_papers/nonlinear/work_table.jl"))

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
        @test_throws "all eight supplied-state" work_table([runs; fresh], bad)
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
        # A below-floor measurement must not disguise a corrupt budget or clock.
        for (file, field, value, message) in (
            ("status", "max_energy_error", -1.0, "invalid work-resolution"),
            ("status", "work_difference", Inf, "invalid work-resolution"),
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
        for energy in (0.0, Inf)
            files = joinpath.(runs, "run.toml")
            originals = read.(files)
            for file in files
                cfg = TOML.parsefile(file)
                cfg["initial_wave_energy"] = energy
                open(io -> TOML.print(io, cfg), file, "w")
            end
            @test_throws "seed-energy control" work_table(runs, bad)
            write.(files, originals)
        end
        trace = joinpath(runs[7], "history.tsv")
        rows = split.(readlines(trace), '\t')
        rows[2][3] = "NaN"
        write(trace, join(join.(rows, '\t'), '\n') * "\n")
        @test_throws "nonfinite work at source corner" work_table(runs, bad)
        @test !ispath(bad)
    end
end
end
