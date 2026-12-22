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

"Return `value` on rank 1 and `usual` on every other rank."
faulty(value, usual) = RANK == 1 ? value : usual
