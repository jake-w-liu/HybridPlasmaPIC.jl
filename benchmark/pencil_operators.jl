# Time and memory of the distributed Fourier operators on 1, 2, 4, ... ranks of one machine, with
# the serial grid for comparison.
#
#   mpiexec -n RANKS julia --threads=1 --project=ENVIRONMENT benchmark/pencil_operators.jl [CELLS]
#
# CELLS is the number of cells along each axis. Each row gives the time of the slowest rank and
# its allocated bytes. `held` is all memory of the grid and its work arrays on one rank, in
# numbers of the grid precision for each owned cell. It does not grow with the number of ranks as
# long as no rank keeps a global field. Times are observations without a gate.
using HybridPlasmaPIC, PencilArrays, PencilFFTs
include("pencil_ranks.jl")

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
        sample = observe(operation, comm; samples = SAMPLES)
        show_row(comm; name, ranks, cells = CELLS, sample..., held)
    end
    return nothing
end

MPI.Init()
for_rank_counts() do comm
    ranks = MPI.Comm_size(comm)
    ranks == 1 && measure(:serial, FourierGrid(N, LENGTHS), () -> zeros(Float64, N), comm)
    grid = distributed_fourier_grid(N, LENGTHS; comm)
    measure(ranks, grid, () -> distributed_field(grid), comm)
end
