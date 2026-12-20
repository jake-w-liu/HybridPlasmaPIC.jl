# Cost of one MPI collective when ranks outnumber the cores of the machine.
# Usage: mpiexec -n RANKS julia --project=ENV benchmark/mpi_oversubscription.jl SETTING
import MPI

length(ARGS) == 1 || error("Usage: mpi_oversubscription.jl SETTING")
const SETTING = only(ARGS)
const SECONDS = 4.0 # measured time per case

function busy(seconds)
    start = time_ns()
    while time_ns() - start < 1e9 * seconds
    end
    return nothing
end

# Every rank makes the same number of calls, chosen from the slowest rank's trial.
function microseconds(call, comm)
    elapsed(count) = @elapsed foreach(_ -> call(), 1:count)
    MPI.Barrier(comm)
    elapsed(5)
    trial = MPI.Allreduce(elapsed(10), MPI.MAX, comm) / 10
    count = clamp(round(Int, SECONDS / trial), 10, 200_000)
    MPI.Barrier(comm)
    total = MPI.Allreduce(elapsed(count), MPI.MAX, comm)
    return (us = round(1e6 * total / count; digits = 1), calls = count)
end

function measure(comm)
    ranks = MPI.Comm_size(comm)
    value, result = [1.0], [0.0]
    send, received = zeros(512 * ranks), zeros(512 * ranks)
    reduce() = MPI.Allreduce!(value, result, MPI.SUM, comm)
    exchange() = MPI.Alltoall!(MPI.UBuffer(send, 512), MPI.UBuffer(received, 512), comm)
    cases = (
        allreduce = reduce,
        alltoall_4KiB = exchange,
        allreduce_after_50us_of_work = () -> (busy(50e-6); reduce()),
    )
    for (name, call) in pairs(cases)
        cost = microseconds(call, comm)
        MPI.Comm_rank(comm) == 0 &&
            println((; setting = SETTING, ranks, cores = Sys.CPU_THREADS, case = name, cost...))
    end
    result[1] == ranks || error("Allreduce returned $(result[1]) on $ranks ranks")
    return nothing
end

MPI.Init()
measure(MPI.COMM_WORLD)
MPI.Finalize()
