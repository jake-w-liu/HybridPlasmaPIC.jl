# Time and memory of the distributed Fourier operators on 1, 2, 4, ... ranks of one machine, with
# the serial grid for comparison.
#
#   mpiexec -n RANKS julia --threads=1 --project=ENVIRONMENT benchmark/pencil_operators.jl [CELLS]
#
# CELLS is the number of cells along each axis. `ms` is the median slowest-rank time in milliseconds
# and `gc` is its collection time. `kb` is the smallest per-trial maximum allocation across ranks in
# decimal kilobytes. `held` is all memory of the grid and its work arrays on one rank, in
# numbers of the grid precision for each owned cell. It does not grow with the number of ranks as
# long as no rank keeps a global field. `error` is the largest difference from the serial result,
# or from the shifted waves, relative to its largest value. Zero references use absolute error.
# Times are observations without a gate.
using HybridPlasmaPIC, PencilArrays, PencilFFTs
include("pencil_ranks.jl")

const CELLS = isempty(ARGS) ? 64 : parse(Int, only(ARGS))
const N, LENGTHS = (CELLS, CELLS, CELLS), (8.0, 8.0, 8.0)
const SAMPLES = 7

# A sum of waves along all axes.
value(I, modes = (1, 2, 3)) = sum(d -> cospi(2 * modes[d] * (I[d] - 1) / N[d]) / d, 1:3)
entries(field) = PencilArrays.global_view(field)
entries(field::Array) = field
function fill_cells!(field)
    foreach(I -> entries(field)[I] = value(Tuple(I)), CartesianIndices(entries(field)))
    return field
end

# Each operation with the fields that hold its result. Projection changes its input.
function operations(grid, field)
    f, g = fill_cells!(field()), field()
    v, w = ntuple(_ -> fill_cells!(field()), 3), ntuple(_ -> field(), 3)
    common = (
        deriv = (() -> deriv!(g, f, grid, 1), (g,)),
        gradient = (() -> gradient!(w, f, grid), w),
        divergence = (() -> divergence!(g, v, grid), (g,)),
        curl = (() -> curl!(w, v, grid), w),
        laplacian = (() -> laplacian!(g, f, grid), (g,)),
        projection = (() -> project_divfree!(v, grid), v),
    )
    grid isa FourierGrid && return common # It has no half-cell shifts.
    shift = () -> staggered_shift!(g, f, grid, (1, 0, -1))
    return (; common..., half_cell_shift = (shift, (g,)))
end
const SERIAL = FourierGrid(N, LENGTHS)
serial_operations() = operations(SERIAL, () -> zeros(Float64, N))
memory(grid, cells) = Base.summarysize(grid) / sizeof(Float64) / cells

function expected_results()
    serial = map(serial_operations()) do (operation, fields)
        operation()
        map(copy, fields)
    end
    # Shift the sampled cosine. On four cells the third harmonic aliases to the first.
    modes = ntuple(d -> min(mod(d, N[d]), mod(-d, N[d])), 3)
    shifted = [value(Tuple(I) .+ (1, 0, -1) ./ 2, modes) for I in CartesianIndices(N)]
    return (; serial..., half_cell_shift = (shifted,))
end

function observe_operator(name, operation, fields, comm)
    name === :projection || return observe(operation, comm; samples = SAMPLES)
    # Each projection must see the same unprojected waves as the single-call reference.
    buffers = map(parent, fields)
    initial = map(copy, buffers)
    reset!() = foreach(copyto!, buffers, initial)
    return observe(operation, comm; samples = SAMPLES, reset!)
end

function measure(ranks, grid, field, comm)
    expected = expected_results()
    held = MPI.Allreduce(memory(grid, length(field())), max, comm)
    for (name, (operation, fields)) in pairs(operations(grid, field))
        sample = observe_operator(name, operation, fields, comm)
        error = relative_error(expected[name], fields, comm)
        show_row(comm; name, ranks, cells = CELLS, sample..., held, error)
    end
    return nothing
end

function measure_serial(comm)
    held = memory(SERIAL, prod(N))
    for (name, (operation, fields)) in pairs(serial_operations())
        sample = observe_operator(name, operation, fields, comm)
        show_row(comm; name, ranks = :serial, cells = CELLS, sample..., held)
    end
    return nothing
end

MPI.Init()
for_rank_counts() do comm
    ranks = MPI.Comm_size(comm)
    ranks == 1 && measure_serial(comm)
    grid = distributed_fourier_grid(N, LENGTHS; comm)
    measure(ranks, grid, () -> distributed_field(grid), comm)
end
