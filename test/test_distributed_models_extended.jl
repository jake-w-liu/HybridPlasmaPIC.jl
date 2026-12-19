using HybridPlasmaPIC, PencilArrays, PencilFFTs, MPI, Test

# Physical-pencil lifecycles added after the core suite, in their own MPI launch
# so the core suite keeps its time budget. Each file checks only what is
# distributed-specific; the physics is covered by the serial package suite.
include("distributed_model_helpers.jl")
ensure_mpi_initialized!()

include("test_distributed_staggered.jl")
include("test_distributed_particle_slabs.jl")
include("test_distributed_empic_fixed_populations.jl")
include("test_distributed_collisional_hybrid.jl")
include("test_distributed_collisional_rank_streams.jl")
include("test_distributed_collisional_live_transfer.jl")
include("test_distributed_mixed_hall_operators.jl")
include("test_distributed_mixed_hall_controller.jl")
