# Run outside MPI. All child launches must succeed. Use a new shared directory.
import MPI

function qualify(args)
    length(args) >= 2 || error("Usage: qualify.jl NEW_DIR RANKS [RANKS ...]")
    root = abspath(args[1])
    sizes = parse.(Int, args[2:end])
    allunique(sizes) && all(p -> p in (2, 4, 8), sizes) ||
        error("Select distinct rank counts from 2, 4 and 8")
    mkdir(root)
    worker = joinpath(@__DIR__, "run.jl")
    julia = `$(Base.julia_cmd()) --startup-file=no --threads=1 --project=$(Base.active_project())`
    function launch(mode, ranks, writers, path)
        cmd = `$(MPI.mpiexec()) -n $ranks $julia $worker $mode $path $writers`
        logfile = joinpath(root, "$mode-$writers-to-$ranks.log")
        println("MPI/CUDA $mode, $writers writer ranks, $ranks active ranks. Log $logfile")
        # A ProcessFailedException can print the full mpiexec environment.
        # Keep the diagnostic in the worker log and propagate failure here.
        ok = open(logfile, "w") do io
            success(pipeline(cmd; stdout = io, stderr = io))
        end
        marker = "Passed MPI/CUDA slabs ($mode, $writers -> $ranks)"
        ok && any(line -> occursin(marker, line), eachline(logfile)) && return true
        reason = ok ? "missing completion record" : "worker failed"
        println(stderr, "MPI/CUDA $mode ($writers -> $ranks) $reason. See $logfile")
        return false
    end
    for writers in sizes
        path = joinpath(root, "writers-$writers")
        launch("write", writers, writers, path) || return false
        for ranks in sizes
            launch("read", ranks, writers, path) || return false
        end
    end
    println("Completed MPI/CUDA qualification for rank counts $sizes")
    return true
end

qualify(ARGS) || exit(1)
