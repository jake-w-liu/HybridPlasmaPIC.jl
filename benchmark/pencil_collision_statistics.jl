# Run the analytic two-beam test on 2, 4, ... ranks. Report signed means per pair.
#   mpiexec -n 8 julia --threads=1 --project=ENVIRONMENT benchmark/pencil_collision_statistics.jl
using HybridPlasmaPIC, PencilFFTs, Test
include("pencil_ranks.jl")
include("../test/support/pencil_collision_statistics.jl")

MPI.Init()
for_rank_counts() do comm
    ranks = MPI.Comm_size(comm)
    ranks == 1 && return
    for name in (:electrostatic, :electromagnetic)
        sample = pencil_beam_statistics(comm, name)
        show_row(comm; ranks, name, sample...)
    end
end
