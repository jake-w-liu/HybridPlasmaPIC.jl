# The old tests of the mixed Hall model, until they are converted.
using HybridPlasmaPIC, MPI, PencilArrays, PencilFFTs, Test

ensure_mpi_initialized!()
include("../distributed_mixed_hall_fixtures.jl")
include("../test_distributed_mixed_hall_boundaries.jl")
include("../test_distributed_mixed_hall_injection.jl") # Uses a model of the file before it.
