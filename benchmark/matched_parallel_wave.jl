# Run from a clean instantiated checkout on Linux.
# julia --startup-file=no --threads=1 --project=. benchmark/matched_parallel_wave.jl whistler
# A fresh directory is required so a previous receipt can never stand in for this trial.
using SHA, TOML

const ROOT = realpath(joinpath(@__DIR__, ".."))
const VALIDATION = joinpath(ROOT, "validation")
const TRIAL = joinpath(VALIDATION, "34_production_parallel_dispersion", "campaign_trial.jl")
const SCORER = joinpath(VALIDATION, "error_matched_campaign.py")
include(TRIAL)

# A deterministic lattice has no seed dependence. Each repeat measures an independent process.
const REPEATS = 3
const SEED = 0
const AMPLITUDE = 1.0e-4
const LIMIT = AMPLITUDE / 50
const LIMITS = Dict("wall_ns" => 300 * 10^9, "host_peak_bytes" => 4 * 2^30)

function store_record(path, fields)
    open(path, "w") do io
        TOML.print(io, fields; sorted = true)
    end
    return path
end

digest(path) = bytes2hex(open(sha256, path))
pin(root, path) =
    Dict("path" => replace(relpath(path, root), '\\' => '/'), "sha256" => digest(path))

function freeze_problem(root, branch)
    problem = store_record(
        joinpath(root, "problem.toml"),
        Dict(
            "branch" => branch,
            "mode" => 1,
            "sample_interval" => 1 / 16,
            "intervals" => 32,
            "amplitude" => AMPLITUDE,
            "reference_uncertainty" => 1e-18,
            "equations" => "u' = i k B, B' = i k u + i k² B, u(0) = k B(0) / rate",
            "normalization" => "Cold uniform density and guide field one, periodic length 2π",
            "loading" => "Continuum eigenvector at nodes or cell lattice points. No noise.",
        ),
    )
    files = map((256, 512)) do bits
        dir = joinpath(root, "reference-$bits")
        setprecision(BigFloat, bits) do
            _campaign_trial(["reference", problem, dir])
        end
        joinpath(dir, "reference.csv")
    end
    read(first(files)) == read(last(files)) || error("Unresolved reference at 256 bits")
    evidence = store_record(
        joinpath(root, "reference.toml"),
        Dict(
            "source_sha256" => digest(TRIAL),
            "rate" => "signed real root of r² - k²r - k² = 0, B = A exp(i r t)",
            "check" => "256 and 512 bit references agreed after rounding to Float64",
            "refined" => pin(root, last(files)),
            "uncertainty" => "1e-18 exceeds 64 ulps at amplitude 1e-4. Times are exact dyadics.",
        ),
    )
    return problem, first(files), evidence
end

function freeze_machine(root, revision)
    machine = joinpath(root, "hardware.txt")
    open(machine, "w") do io
        println(io, readchomp(`uname -srm`))
        println(io, readchomp(`lscpu`))
        println(io, first(readlines("/proc/meminfo")))
        for line in eachline("/proc/self/status")
            startswith(line, "Cpus_allowed_list") && println(io, line)
        end
        println(io, "One CPU process at a time. Inherit affinity. Rotate order by one per round.")
        println(io, "No network, accelerator or inter-rank transfers during measurement.")
    end
    manifest = joinpath(ROOT, "Manifest.toml")
    build = store_record(
        joinpath(root, "build.toml"),
        Dict(
            "revision" => revision,
            "julia" => string(VERSION),
            "target" => get(ENV, "JULIA_CPU_TARGET", "native"),
            "manifest" => pin(root, cp(manifest, joinpath(root, "Manifest.toml"))),
            "project" =>
                pin(root, cp(joinpath(ROOT, "Project.toml"), joinpath(root, "Project.toml"))),
            "scorer_sha256" => digest(SCORER),
            "julia_threads" => 1,
            "blas_threads" => 1,
        ),
    )
    return machine, build
end

function freeze_variants(root, revision, build)
    variants = Dict{String,Any}[]
    for cells in (16, 32), solver in ("hall", "hybrid")
        name = "$solver-$cells"
        # At both resolutions the phase of the highest Hall mode stays below π/2 per step.
        config = store_record(
            joinpath(root, "$name.toml"),
            Dict(
                "cells" => cells,
                "solver" => solver,
                "dt" => 1 / (8cells),
                "particles_per_cell" => 16,
                "subcycles" => solver == "hall" ? 1 : 8,
            ),
        )
        push!(
            variants,
            Dict(
                "id" => name,
                "implementation" => solver,
                "revision" => revision,
                "backend" => "serial",
                "nodes" => 1,
                "ranks" => 1,
                "threads_per_rank" => 1,
                "devices" => 0,
                "configuration" => pin(root, config),
                "build" => pin(root, build),
                "limits" => LIMITS,
            ),
        )
    end
    return variants
end

function trial(root, variant, repeat, fingerprint; project = ROOT, driver = TRIAL)
    name = variant["id"]
    dir = mkpath(joinpath(root, "runs", name, "$SEED-$repeat"))
    output = joinpath(dir, "output")
    log = joinpath(dir, "process.log")
    problem = joinpath(root, "problem.toml")
    config = joinpath(root, variant["configuration"]["path"])
    child = `$(Base.julia_cmd()) --startup-file=no --threads=1 --project=$project`
    cmd = addenv(`$child $driver observe $problem $config $output`, "OPENBLAS_NUM_THREADS" => "1")
    println("Starting ", name, " repeat ", repeat)
    flush(stdout)
    ok, elapsed = open(log, "w") do io
        if project == ROOT
            println(io, cmd.exec)
        else
            println(
                io,
                "Julia ",
                VERSION,
                " --startup-file=no --threads=1 ",
                basename(driver),
                " observe problem.toml ",
                basename(config),
                " output",
            )
        end
        flush(io)
        start = time_ns()
        process = run(pipeline(ignorestatus(cmd); stdout = io, stderr = io))
        success(process), Int(time_ns() - start)
    end
    record = Dict{String,Any}(
        "schema" => 1,
        "variant" => name,
        "campaign_sha256" => fingerprint,
        "seed" => SEED,
        "repeat" => repeat,
        "log" => pin(dir, log),
    )
    if ok
        timing = TOML.parsefile(joinpath(output, "measurement.toml"))
        timing["wall_ns"] = elapsed
        record["measurement"] = timing
        record["observations"] = pin(dir, joinpath(output, "observations.csv"))
        record["status"] = "ok"
        println((; name, repeat, timing))
    else
        record["status"] = "failed"
        record["reason"] = "The observation process failed. See process.log."
        println(stderr, read(log, String))
    end
    store_record(joinpath(dir, "receipt.toml"), record)
    return ok
end

function main(branch)
    branch in ("whistler", "ioncyclotron") || error("Expected whistler or ioncyclotron")
    Threads.nthreads() == 1 || error("Use one Julia thread")
    run(`git -C $ROOT diff --exit-code --quiet HEAD --`)
    revision = readchomp(`git -C $ROOT rev-parse HEAD`)
    root = mkdir(joinpath(mkpath("results"), "parallel-$branch"))
    problem, reference, evidence = freeze_problem(root, branch)
    machine, build = freeze_machine(root, revision)
    variants = freeze_variants(root, revision, build)
    campaign = store_record(
        joinpath(root, "campaign.toml"),
        Dict(
            "schema" => 1,
            "id" => "parallel-$branch",
            "seeds" => [SEED],
            "repeats" => REPEATS,
            "problem" => pin(root, problem),
            "hardware" => pin(root, machine),
            "reference" => pin(root, reference),
            "reference_evidence" => pin(root, evidence),
            "variant" => variants,
        ),
    )
    # Observable order is part of the CSV contract.
    open(campaign, "a") do io
        for name in ("B_real", "B_imag")
            println(io, "\n[observable.$name]\nnorm = \"maximum\"\nmax_error = $LIMIT")
        end
    end
    fingerprint = digest(campaign)
    println((; branch, revision, fingerprint, julia = VERSION, cpu = Sys.CPU_NAME))
    flush(stdout)
    successful = true
    for repeat = 1:REPEATS, variant in circshift(variants, 1 - repeat)
        successful &= trial(root, variant, repeat, fingerprint)
    end
    report = joinpath(root, "report.json")
    score = `python3 -B $SCORER $campaign --sha256 $fingerprint`
    result = run(pipeline(ignorestatus(score); stdout = report))
    println(read(report, String))
    success(result) || error("Campaign scoring failed or a resource group had no eligible variant")
    successful || error("At least one observation process failed")
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(only(ARGS))
end
