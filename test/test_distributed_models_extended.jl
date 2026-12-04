using HybridPlasmaPIC, PencilArrays, PencilFFTs, MPI, Test

# Physical-pencil lifecycles added after the core suite. CI launches each part
# as its own MPI job (`tools/ci_distributed_fft.jl models-extended ENV RANKS PART`)
# so every part has its own time limit; with no argument all parts run in order.
include("distributed_model_helpers.jl")
# Parts may run alone, so none may rely on another part having initialized MPI.
ensure_mpi_initialized!()

const DISTRIBUTED_EXTENDED_PARTS = (
    "staggered" => "test_distributed_staggered.jl",
    "empic-fixed" => "test_distributed_empic_fixed_populations.jl",
    "collisional-hybrid" => "test_distributed_collisional_hybrid.jl",
    "rank-streams" => "test_distributed_collisional_rank_streams.jl",
    "mixed-hall" => "test_distributed_mixed_hall_controller.jl",
)

let known = first.(DISTRIBUTED_EXTENDED_PARTS), selected = isempty(ARGS) ? collect(known) : ARGS

    for part in selected
        part in known || error(
            "Unknown extended distributed part $(repr(part)); expected one of $(join(known, ", "))",
        )
    end
    for (part, filename) in DISTRIBUTED_EXTENDED_PARTS
        part in selected && include(filename)
    end
end
