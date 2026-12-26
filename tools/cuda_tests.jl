# Run from a clean checkout with Julia 1.13 or newer. The command-line
# entry point always asks for a real GPU. CI also calls the host subset.
module CUDATests
using Pkg

const ROOT = dirname(@__DIR__)

function require_standalone()
    # The suite launches its own three-rank restore. The test driver interprets
    # arguments on an existing MPI rank as exact filenames instead of prefixes.
    haskey(ENV, "PMI_RANK") && error("Run the CUDA suite outside MPI (PMI_RANK is set)")
end

function prepare(directory, release)
    require_standalone()
    VERSION >= v"1.13" || error("HybridPlasmaPIC requires Julia 1.13 or later")
    # Match the CUDA matrix. A VersionNumber pins the declared floor,
    # whereas the string "6" lets Pkg solve for a supported 6.x release.
    release in ("6", "6.4.1") || error("expected CUDA.jl 6 or 6.4.1")
    requirement = release == "6" ? release : VersionNumber(release)
    Pkg.activate(directory)
    Pkg.develop(path = ROOT)
    Pkg.add([Pkg.PackageSpec(name = "CUDA", version = requirement), Pkg.PackageSpec("MPI")])
    Pkg.status()
end

function run_tests(directory; hardware = true)
    require_standalone()
    file = joinpath(ROOT, "test", "runtests.jl")
    prefix = hardware ? "device/cuda" : "device/cuda_host"
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$directory $file $prefix`
    println("Testing $prefix on Julia $VERSION ($(Sys.KERNEL), $(Sys.ARCH))")
    flush(stdout)
    # Always select every matching file. A worker queue can mark the whole
    # prefix as taken, and a fault-injection job can change the code under test.
    clean = addenv(
        cmd,
        "HPIC_TEST_SHARE" => "1/1",
        "HPIC_TEST_PROCESSES" => "1",
        "HPIC_TEST_QUEUE" => nothing,
        "HPIC_TEST_TRACE" => nothing,
        "HPIC_SEEDED_DEFINITION" => nothing,
        "HPIC_SEEDED_FAULTS" => nothing,
        "HPIC_SEEDED_FAULT_SHARE" => nothing,
    )
    run(clean)
end

function main(args)
    length(args) <= 1 || error("usage: julia tools/cuda_tests.jl [6|6.4.1]")
    release = isempty(args) ? "6" : only(args)
    mktempdir() do directory
        prepare(directory, release)
        run_tests(directory)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
end
