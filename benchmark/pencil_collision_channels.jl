# Run six isolated Coulomb channels and continue their combined two-rank checkpoint.
#   mpiexec -n 8 julia --threads=1 --project=ENVIRONMENT benchmark/pencil_collision_channels.jl
using HybridPlasmaPIC, PencilFFTs, Test
include("pencil_ranks.jl")
include("../test/support/pencil_fields.jl")
include("../test/support/pencil_particles.jl")
include("../test/support/pencil_collisions.jl")
include("../test/support/pencil_collision_channels.jl")

world = MPI.COMM_WORLD
MPI.Comm_size(world) in (2, 4, 8) || error("launch on 2, 4 or 8 ranks")
directory = MPI.bcast(MPI.Comm_rank(world) == 0 ? mktempdir() : nothing, 0, world)
try
    for_rank_counts() do comm
        ranks = MPI.Comm_size(comm)
        ranks == 1 && return
        ranks == 2 && channel_save(comm, directory)
        result = pencil_channels(comm, directory)
        show_row(comm; result...)
    end
finally
    MPI.Comm_rank(world) == 0 && rm(directory; recursive = true)
end
