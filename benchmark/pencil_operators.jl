# Time and memory of the distributed Fourier operators on 1, 2, 4, ... ranks of one machine, with
# the serial grid for comparison.
#
#   mpiexec -n RANKS julia --threads=1 --project=ENVIRONMENT benchmark/pencil_operators.jl [CELLS]
#
# CELLS is the number of cells along each axis. Each row gives the time of the slowest rank and
# its allocated bytes. `held` is all memory of the grid and its work arrays on one rank, in
# numbers of the grid precision for each owned cell. It does not grow with the number of ranks as
# long as no rank keeps a global field. Times are observations without a gate.
import MPI
using HybridPlasmaPIC, PencilArrays, PencilFFTs

const CELLS = isempty(ARGS) ? 64 : parse(Int, only(ARGS))
const N, LENGTHS = (CELLS, CELLS, CELLS), (8.0, 8.0, 8.0)
const SAMPLES = 7

# A sum of waves along all axes.
value(I) = sum(d -> cospi(2 * d * (I[d] - 1) / N[d]) / d, 1:3)
entries(field) = PencilArrays.global_view(field)
entries(field::Array) = field
function fill_cells!(field)
    foreach(I -> entries(field)[I] = value(Tuple(I)), CartesianIndices(entries(field)))
    return field
end

# The median wall time and the least allocation of the slowest rank, after one warm-up call.
function observe(operation, comm)
    operation()
    samples = map(1:SAMPLES) do _
        MPI.Barrier(comm)
        sample = @timed operation()
        MPI.Allreduce([sample.time, Float64(sample.bytes)], max, comm)
    end
    sort!(samples; by = first)
    return (ms = 1e3 * samples[(end+1)÷2][1], kb = minimum(last, samples) / 1e3)
end

function operations(grid, field)
    f, g = fill_cells!(field()), field()
    v, w = ntuple(_ -> fill_cells!(field()), 3), ntuple(_ -> field(), 3)
    common = (
        deriv = () -> deriv!(g, f, grid, 1),
        gradient = () -> gradient!(w, f, grid),
        divergence = () -> divergence!(g, v, grid),
        curl = () -> curl!(w, v, grid),
        laplacian = () -> laplacian!(g, f, grid),
        projection = () -> project_divfree!(v, grid),
    )
    grid isa FourierGrid && return common # It has no half-cell shifts.
    return (; common..., half_cell_shift = () -> staggered_shift!(g, f, grid, (1, 0, -1)))
end

function measure(ranks, grid, field, comm)
    held = Base.summarysize(grid) / sizeof(Float64) / length(field())
    held = MPI.Allreduce(held, max, comm)
    for (name, operation) in pairs(operations(grid, field))
        sample = observe(operation, comm)
        MPI.Comm_rank(comm) == 0 && println((; name, ranks, cells = CELLS, sample..., held))
    end
    MPI.Comm_rank(comm) == 0 && flush(stdout)
    return nothing
end

MPI.Init()
let world = MPI.COMM_WORLD, rank = MPI.Comm_rank(world), ranks = 1
    while ranks <= MPI.Comm_size(world)
        # The other ranks wait at the barrier.
        comm = MPI.Comm_split(world, rank < ranks ? 0 : 1, rank)
        if rank < ranks
            ranks == 1 &&
                measure(:serial, FourierGrid(N, LENGTHS), () -> zeros(Float64, N), comm)
            grid = distributed_fourier_grid(N, LENGTHS; comm)
            measure(ranks, grid, () -> distributed_field(grid), comm)
        end
        MPI.Barrier(world)
        ranks *= 2
    end
end
