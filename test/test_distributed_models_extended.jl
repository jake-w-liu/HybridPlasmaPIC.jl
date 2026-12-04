using HybridPlasmaPIC, PencilArrays, PencilFFTs, MPI, Test

# Physical-pencil lifecycles added after the core suite. They run as a separate
# MPI launch with their own CI step so the core suite keeps its time budget.
include("distributed_model_helpers.jl")

include("test_distributed_staggered.jl")
include("test_distributed_empic_fixed_populations.jl")
include("test_distributed_collisional_hybrid.jl")
include("test_distributed_collisional_rank_streams.jl")
include("test_distributed_mixed_hall_controller.jl")
