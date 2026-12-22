# Run the package tests. Arguments select files by the start of their path, so
#
#   Pkg.test("HybridPlasmaPIC"; test_args = ["particles", "models/empic"])
#
# runs particles/*.jl and models/empic*.jl. README.md holds the rules for writing a test.
using HybridPlasmaPIC, Serialization, Test
import MPI

include("support/TestSupport.jl")
using .TestSupport: ReportedTestSet

if haskey(ENV, "HPIC_SEEDED_DEFINITION") # tools/seeded_faults.jl starts the ranks with it.
    import PencilArrays, PencilFFTs # The definition can be in their extension.
    Core.eval(deserialize(ENV["HPIC_SEEDED_DEFINITION"])...)
end

# From the arithmetic up to the models, so that the first failure is the most basic one.
const DIRECTORIES = [
    "utils",
    "parallel",
    "meshes",
    "particles",
    "boundaries",
    "coupling",
    "fields",
    "electrons",
    "integrators",
    "initial_conditions",
    "models",
    "raycon",
    "io",
    "diagnostics",
    "verification",
    "quality",
    "mpi",
    "device",
]
# Nearly all of the time of these files is compilation, which level 0 cuts in half. The kernels
# that they call have their own tests, which run at the usual level.
const MOSTLY_COMPILED = r"^(integrators|initial_conditions|models)/"
const ON_RANKS = haskey(ENV, "PMI_RANK") # Set by the MPICH launcher.
const QUEUE = get(ENV, "HPIC_TEST_QUEUE", "") # Set by run_in_processes.

# The files that are not converted yet. The others with such names need a device, or another
# test runs them.
const NO_TEST = r"cuda|distributed|gathered|bigfloat_range"
is_old_test(file) = startswith(file, r"test_|tps_") && !occursin(NO_TEST, file)

function selected_files()
    files = filter(is_old_test, readdir(@__DIR__))
    for directory in filter(name -> isdir(joinpath(@__DIR__, name)), DIRECTORIES)
        for file in filter(endswith(".jl"), readdir(joinpath(@__DIR__, directory)))
            push!(files, "$directory/$file")
        end
    end
    # Device tests need the hardware and run only on request.
    isempty(ARGS) && return filter(!startswith("device/"), files)
    for argument in ARGS
        any(startswith(argument), files) || error("No test file starts with $argument")
    end
    return filter(file -> any(prefix -> startswith(file, prefix), ARGS), files)
end

# HPIC_TEST_SHARE = "K/N" takes every N-th file from the K-th on, so that N jobs share the files.
function share(files)
    k, n = parse.(Int, split(get(ENV, "HPIC_TEST_SHARE", "1/1"), '/'))
    return files[k:n:end]
end

# Each file gets its own module, so files cannot depend on each other. The name of a file can be
# that of a function which the package exports, so the name of the module gets an addition.
function run_file(file)
    name = Symbol(replace(first(splitext(file)), r"\W" => '_'), "_module")
    sandbox = @eval(Main, module $name end)
    Base.include(sandbox, joinpath(@__DIR__, file))
    return nothing
end

# Take a file of the queue. Only one process can create its directory.
function take(index)
    try
        mkdir(joinpath(QUEUE, string(index)))
        return true
    catch err
        err isa Base.IOError && err.code == Base.UV_EEXIST || rethrow()
        return false
    end
end

function run_files(files)
    for (index, file) in enumerate(files)
        isempty(QUEUE) || take(index) || continue
        @testset "$file" begin
            run_file(file)
        end
    end
end

# Start this script up to `count` times. Each process runs the next file that no other has taken.
# The times of the files appear at once, and all other output of a process when it has ended.
function run_in_processes(files, count; options = ``)
    mktempdir() do queue
        julia = `$(Base.julia_cmd()) $options --project=$(Base.active_project())`
        command = `$julia $(@__FILE__) $files`
        command = addenv(ignorestatus(command), "HPIC_TEST_QUEUE" => queue)
        logs = [joinpath(queue, "$i.log") for i = 1:min(count, length(files))]
        processes = [run(pipeline(command; stdout = log, stderr); wait = false) for log in logs]
        for (log, process) in zip(logs, processes)
            wait(process)
            write(stdout, read(log))
            @test success(process)
        end
    end
end

# One launch shares the compilation between the MPI files. Every rank starts this script. Nearly
# all of the time is compilation, which level 0 cuts to a third. The kernels that the ranks call
# have their own tests, which run at the usual level.
function launch_ranks(files; options = ``)
    ranks = get(ENV, "HPIC_MPI_RANKS", "4")
    julia = `$(Base.julia_cmd()) -O0 --threads=1 $options --project=$(Base.active_project())`
    return `$(MPI.mpiexec()) -n $ranks $julia $(@__FILE__) $files`
end

@testset ReportedTestSet failfast = ON_RANKS "HybridPlasmaPIC" begin
    if ON_RANKS || !isempty(QUEUE)
        run_files(ARGS)
    else
        serial = share(filter(!startswith("mpi/"), selected_files()))
        parallel = share(filter(startswith("mpi/"), selected_files()))
        count = parse(Int, get(ENV, "HPIC_TEST_PROCESSES", "1"))
        if min(count, length(serial)) > 1
            models = filter(contains(MOSTLY_COMPILED), serial)
            run_in_processes(setdiff(serial, models), count)
            run_in_processes(models, count; options = `-O0`)
        else
            run_files(serial)
        end
        isempty(parallel) || @testset "mpi" begin
            @test success(run(ignorestatus(launch_ranks(parallel))))
        end
    end
end

if !ON_RANKS && haskey(ENV, "HPIC_SEEDED_FAULTS")
    include("../tools/seeded_faults.jl")
    if all(startswith("mpi/"), selected_files())
        import PencilArrays, PencilFFTs # The faults can be in their extension.
        launch = launch_ranks(selected_files(); options = `--code-coverage=none`)
        SeededFaults.main_on_ranks(launch, split(ENV["HPIC_SEEDED_FAULTS"]))
    else
        SeededFaults.main(run_file, selected_files(), split(ENV["HPIC_SEEDED_FAULTS"]))
    end
end
