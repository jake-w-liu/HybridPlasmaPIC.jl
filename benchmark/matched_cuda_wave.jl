# Same physical problem, tolerances and repetition count as the serial
# campaign. The checkout must be clean. Run in an environment with CUDA,
# FFTW, MPI and the checkout as a developed package.
include("matched_parallel_wave.jl")
const GPU_TRIAL = joinpath(@__DIR__, "matched_cuda_wave_observe.jl")

function freeze_workstation(root, revision, project)
    gpu = readchomp(`nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv`)
    machine = store_record(
        joinpath(root, "hardware.toml"),
        Dict(
            "kernel" => string(Sys.KERNEL),
            "arch" => string(Sys.ARCH),
            "cpu" => first(Sys.cpu_info()).model,
            "logical_cpus" => Sys.CPU_THREADS,
            "ram_bytes" => Int(Sys.total_memory()),
            "gpu" => gpu,
            "gpu_ordinal" => 0,
            "nodes" => 1,
            "placement" => "One process at a time with inherited affinity. Shared workstation.",
            "order" => "Rotate by one position per round. Each trial uses a new Julia process.",
            "traffic" => "CUPTI copies during construction, advance and sampling in both directions. Device-local copies excluded.",
            "timing" => "Wall includes process startup, imports, CUPTI and files. Setup and steady exclude Julia compilation within each phase. CUDA synchronized at both boundaries.",
            "memory" => "Process high water and CUDA memory pool reserved high water. Excludes GPU context and non-pool library storage.",
            "interconnect" => "One local PCIe GPU. No inter-node links.",
        ),
    )
    state = TOML.parsefile(joinpath(project, "Manifest.toml"))
    checkout = only(state["deps"]["HybridPlasmaPIC"])
    realpath(abspath(project, checkout["path"])) == ROOT ||
        error("The project must point to this clean checkout")
    dependencies = Dict(
        name => only(state["deps"][name])["version"] for
        name in ("CUDA", "FFTW", "MPI", "SpectralOperators")
    )
    # Preserve the exact package versions and tree identifiers without
    # embedding a machine-specific path to the checkout.
    checkout["path"] = "<checkout>"
    inventory = store_record(joinpath(root, "packages.toml"), state)
    build = store_record(
        joinpath(root, "build.toml"),
        Dict(
            "revision" => revision,
            "julia" => string(VERSION),
            "dependencies" => dependencies,
            "target" => get(ENV, "JULIA_CPU_TARGET", "native"),
            "packages" => pin(root, inventory),
            "scorer_sha256" => digest(SCORER),
            "device_driver_sha256" => digest(GPU_TRIAL),
            "serial_driver_sha256" => digest(TRIAL),
            "julia_threads" => 1,
            "blas_threads" => 1,
        ),
    )
    return machine, build
end

function matched_variants(root, revision, build)
    variants = Dict{String,Any}[]
    for cells in (16, 32),
        (backend, precision) in
        (("serial", "Float64"), ("device", "Float32"), ("device", "Float64"))

        name = "$backend-$precision-$cells"
        device = backend == "device"
        config = store_record(
            joinpath(root, "$name.toml"),
            Dict(
                "cells" => cells,
                "solver" => "hybrid",
                "precision" => precision,
                "dt" => 1 / (8cells),
                "particles_per_cell" => 16,
                "subcycles" => 8,
            ),
        )
        limits = copy(LIMITS)
        if device
            limits["device_peak_bytes"] = 2^30
            limits["host_device_bytes"] = 16 * 2^20
        end
        push!(
            variants,
            Dict(
                "id" => name,
                "implementation" => "hybrid-$precision",
                "revision" => revision,
                "backend" => backend,
                "nodes" => 1,
                "ranks" => 1,
                "threads_per_rank" => 1,
                "devices" => Int(device),
                "configuration" => pin(root, config),
                "build" => pin(root, build),
                "limits" => limits,
            ),
        )
    end
    return variants
end

function preregister(branch, revision, project, root)
    mkdir(root)
    problem, reference, evidence = freeze_problem(root, branch)
    machine, build = freeze_workstation(root, revision, project)
    variants = matched_variants(root, revision, build)
    campaign = store_record(
        joinpath(root, "campaign.toml"),
        Dict(
            "schema" => 1,
            "id" => "cuda-$branch",
            "seeds" => [SEED],
            "repeats" => REPEATS,
            "problem" => pin(root, problem),
            "hardware" => pin(root, machine),
            "reference" => pin(root, reference),
            "reference_evidence" => pin(root, evidence),
            "variant" => variants,
        ),
    )
    open(campaign, "a") do io
        for name in ("B_real", "B_imag")
            println(io, "\n[observable.$name]\nnorm = \"maximum\"\nmax_error = $LIMIT")
        end
    end
    fingerprint = digest(campaign)
    write(joinpath(root, "campaign.sha256"), fingerprint * "\n")
    println((; branch, revision, fingerprint, julia = VERSION))
    flush(stdout)
    return (; root, campaign, fingerprint, variants)
end

function compare_cuda(destination, branches)
    Threads.nthreads() == 1 || error("Run on one Julia thread")
    VERSION >= v"1.13" || error("Julia 1.13 or later required")
    !isempty(branches) && all(in(("whistler", "ioncyclotron")), branches) ||
        error("Specify whistler or ioncyclotron or both")
    run(`git -C $ROOT diff --exit-code --quiet HEAD --`)
    revision = readchomp(`git -C $ROOT rev-parse HEAD`)
    project = dirname(Base.active_project())
    mkdir(destination)
    sets = map(branches) do branch
        preregister(branch, revision, project, joinpath(destination, branch))
    end
    ok = true
    for (; root, campaign, fingerprint, variants) in sets
        for repeat = 1:REPEATS, variant in circshift(variants, 1 - repeat)
            driver = variant["backend"] == "serial" ? TRIAL : GPU_TRIAL
            while Sys.free_memory() < parse(Int, get(ENV, "HPIC_MIN_FREE_BYTES", "0"))
                sleep(10)
            end
            digest(campaign) == fingerprint || error("Campaign changed")
            ok &= trial(root, variant, repeat, fingerprint; project, driver)
        end
        report = joinpath(root, "report.json")
        python = Sys.iswindows() ? "python" : "python3"
        cmd = `$python -B $SCORER $campaign --sha256 $fingerprint`
        result = run(pipeline(ignorestatus(cmd); stdout = report))
        println((; report, exitcode = result.exitcode))
        flush(stdout)
        ok &= success(result)
    end
    ok || error("A trial failed or a group has no eligible configuration. See reports.")
end

if abspath(PROGRAM_FILE) == @__FILE__
    compare_cuda(first(ARGS), ARGS[2:end])
end
