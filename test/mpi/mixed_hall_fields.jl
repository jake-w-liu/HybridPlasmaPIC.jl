# The old tests of the mixed Hall model, until they are converted.
using HybridPlasmaPIC, MPI, PencilArrays, PencilFFTs, Test

ensure_mpi_initialized!()
include("../test_distributed_mixed_hall_operators.jl")
include("../test_distributed_mixed_hall_conduction.jl")
