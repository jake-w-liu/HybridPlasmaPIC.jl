# Timing on 1, 2, 4, ... of the MPI ranks of a run. Other scripts include this file.
import MPI, PencilArrays

# Keep the elapsed and collection times on the same rank. A maximum selects an actual
# observation, so an exact comparison also keeps all ties. Report the largest GC time
# among the tied ranks. The peak allocation can occur on any rank.
function slowest_sample(sample, comm)
    time, bytes = MPI.Allreduce([sample.time, Float64(sample.bytes)], max, comm)
    collection = MPI.Allreduce(sample.time == time ? sample.gctime : 0.0, max, comm)
    return (time, collection, bytes)
end

# Take the lower median of the slowest wall times and its GC component in milliseconds.
# In kilobytes, report the smallest of the per-trial peak allocations across ranks.
# An in-place operation can restore its input after warmup and before each timed trial.
function observe(operation, comm; samples, warmup = true, reset! = nothing)
    warmup && operation()
    rows = map(1:samples) do _
        reset! === nothing || reset!()
        MPI.Barrier(comm)
        sample = @timed operation()
        slowest_sample(sample, comm)
    end
    sort!(rows; by = first)
    time, collection, _ = rows[(end+1)÷2]
    return (ms = 1e3 * time, gc = 1e3 * collection, kb = minimum(last, rows) / 1e3)
end

# The median times in milliseconds to save a model, to load it, to diagnose it and to start it
# again. `save` and `load!` take the name of a directory that all ranks share.
function observe_service(save, load!, diagnose, start!, comm; samples)
    directory = MPI.bcast(MPI.Comm_rank(comm) == 0 ? mktempdir() : nothing, comm)
    time(operation) = observe(operation, comm; samples).ms
    saved, loaded = time(() -> save(directory)), time(() -> load!(directory))
    return (save = saved, load = loaded, report = time(diagnose), start = time(start!))
end

# Call `f(comm)` on the first 1, 2, 4, ... ranks, while the other ranks wait.
function for_rank_counts(f)
    world = MPI.COMM_WORLD
    rank, ranks = MPI.Comm_rank(world), 1
    while ranks <= MPI.Comm_size(world)
        comm = MPI.Comm_split(world, rank < ranks ? 0 : nothing, rank)
        rank < ranks && f(comm)
        MPI.Barrier(world)
        ranks *= 2
    end
    return nothing
end

# The largest difference between divided fields and the arrays `whole`, relative to the largest
# value of these arrays. Use absolute error when the reference is identically zero.
function relative_error(whole, fields, comm)
    errors = map(whole, fields) do array, field
        part = PencilArrays.global_view(field)
        maximum(I -> abs(part[I] - array[I]), CartesianIndices(part))
    end
    delta = MPI.Allreduce(Float64(maximum(errors)), max, comm)
    scale = maximum(maximum.(abs, whole))
    return iszero(scale) ? delta : delta / scale
end

function show_row(comm; row...)
    MPI.Comm_rank(comm) == 0 && println((; row...))
    flush(stdout)
    return nothing
end
