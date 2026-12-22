# Access to the global cells of fields that are divided between ranks. A test file includes
# this one after `using HybridPlasmaPIC, Test, Main.TestSupport`.
import MPI, PencilArrays, PencilFFTs # Together they load the distributed package extension.

ensure_mpi_initialized!()
const RANK = mpi_comm_rank()
const EXT = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICPencilFFTSExt)

"""
    fill_cells!(values, field)

Fill the cells of this rank from a global array, or from a function of the zero-based index of
the global cell.
"""
function fill_cells!(f, field)
    cells = PencilArrays.global_view(field)
    foreach(I -> cells[I] = f(Tuple(I) .- 1), CartesianIndices(cells))
    return field
end
fill_cells!(values::AbstractArray, field) = fill_cells!(cell -> values[(cell .+ 1)...], field)

"Return the largest difference between `field` and such values in the cells of this rank."
function largest_error(f, field)
    cells = PencilArrays.global_view(field)
    return maximum(I -> abs(cells[I] - f(Tuple(I) .- 1)), CartesianIndices(cells))
end
largest_error(values::AbstractArray, field) = largest_error(cell -> values[(cell .+ 1)...], field)

marker(c) = cell -> c + cell[1] / 8 + cell[2] / 64 + cell[3] / 512

"""
    mark!(fields)

Store another number in each cell of each field. Afterwards [`is_marked`](@ref) tells on every
rank whether its cells still hold these numbers, also in fields that are divided differently.
"""
mark!(fields) = foreach((c, field) -> fill_cells!(marker(c), field), eachindex(fields), fields)
is_marked(fields) = all(c -> iszero(largest_error(marker(c), fields[c])), eachindex(fields))

"Call `f(comm)` on the ranks 0 and 1, which share this communicator. The other ranks wait."
function on_two_ranks(f)
    comm = MPI.Comm_split(MPI.COMM_WORLD, RANK < 2 ? 0 : nothing, RANK)
    RANK < 2 && f(comm)
    MPI.Barrier(MPI.COMM_WORLD)
    return nothing
end

"Return `value` on rank 1 and `usual` on every other rank."
faulty(value, usual) = RANK == 1 ? value : usual

"Call `f()` while rank 1 replaces subnormal numbers by zero, which no model accepts."
function without_subnormals(f)
    set_zero_subnormals(RANK == 1)
    try
        return f()
    finally
        set_zero_subnormals(false)
    end
end
