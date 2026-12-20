using HybridPlasmaPIC, PencilArrays, PencilFFTs, MPI, Test

# Physical-pencil lifecycles added after the core suite, in their own MPI launch
# so the core suite keeps its time budget. Each file checks only what is
# distributed-specific; the physics is covered by the serial package suite.
# Optional arguments select independent groups, so that jobs can share the compilation.
include("distributed_model_helpers.jl")
ensure_mpi_initialized!()

const EXTENDED_GROUPS = (
    "collisional",
    "mixed-hall-fields",
    "mixed-hall-controller",
    "mixed-hall-boundaries",
    "other",
)
const SELECTED_GROUPS = isempty(ARGS) ? EXTENDED_GROUPS : Tuple(ARGS)
SELECTED_GROUPS ⊆ EXTENDED_GROUPS || error("Unsupported extended model groups: $SELECTED_GROUPS")

if "other" in SELECTED_GROUPS
    include("test_distributed_staggered.jl")
    include("test_distributed_particle_slabs.jl")
    include("test_distributed_empic_fixed_populations.jl")
end
if "mixed-hall-fields" in SELECTED_GROUPS
    include("test_distributed_mixed_hall_operators.jl")
    include("test_distributed_mixed_hall_conduction.jl")
end
if !isdisjoint(("mixed-hall-controller", "mixed-hall-boundaries"), SELECTED_GROUPS)
    include("distributed_mixed_hall_fixtures.jl")
end
if "mixed-hall-controller" in SELECTED_GROUPS
    include("test_distributed_mixed_hall_controller.jl")
end
if "mixed-hall-boundaries" in SELECTED_GROUPS
    include("test_distributed_mixed_hall_boundaries.jl")
    # Uses a model of the file before it.
    include("test_distributed_mixed_hall_injection.jl")
end
if "collisional" in SELECTED_GROUPS
    # The live transfer file uses fixtures of the two files before it.
    include("test_distributed_collisional_hybrid.jl")
    include("test_distributed_collisional_rank_streams.jl")
    include("test_distributed_collisional_live_transfer.jl")
end
