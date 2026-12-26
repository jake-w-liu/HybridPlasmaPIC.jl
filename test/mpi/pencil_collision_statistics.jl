# Cross-species scattering of two unequal-weight beams on actual pencils.
using HybridPlasmaPIC, Test
import MPI, PencilArrays, PencilFFTs
include("../support/pencil_collision_statistics.jl")

ensure_mpi_initialized!()
@testset "Unequal-weight scattering in $name" for name in (:electrostatic, :electromagnetic)
    pencil_beam_statistics(MPI.COMM_WORLD, name)
end
