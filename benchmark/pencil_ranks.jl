# Timing on 1, 2, 4, ... of the MPI ranks of a run. Other scripts include this file.
import MPI, PencilArrays

# The median wall time in milliseconds and the least allocation in kilobytes of the slowest rank,
# after one warm-up call.
function observe(operation, comm; samples)
    operation()
    rows = map(1:samples) do _
        MPI.Barrier(comm)
        sample = @timed operation()
        MPI.Allreduce([sample.time, Float64(sample.bytes)], max, comm)
    end
    sort!(rows; by = first)
    return (ms = 1e3 * rows[(end+1)÷2][1], kb = minimum(last, rows) / 1e3)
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
# value of these arrays.
function relative_error(whole, fields, comm)
    errors = map(whole, fields) do array, field
        part = PencilArrays.global_view(field)
        maximum(I -> abs(part[I] - array[I]), CartesianIndices(part))
    end
    return MPI.Allreduce(Float64(maximum(errors)), max, comm) / maximum(maximum.(abs, whole))
end

function show_row(comm; row...)
    MPI.Comm_rank(comm) == 0 && println((; row...))
    flush(stdout)
    return nothing
end
