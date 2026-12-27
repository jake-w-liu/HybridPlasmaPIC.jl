# Run under mpiexec with four local ranks from the checkout root. The
# ordinary test runner launches MPI itself when PMI_RANK is absent.
using HybridPlasmaPIC, Test, MPI, PencilFFTs, PencilArrays
ensure_mpi_initialized!()
rank = mpi_comm_rank()
@assert MPI.Comm_size(MPI.COMM_WORLD) == 4
ENV["PMI_RANK"] = string(rank)
include(joinpath(pwd(), "test/support/TestSupport.jl"))
directory = only(ARGS)
mkpath(directory)
open(joinpath(directory, "opening-$rank.log"), "w") do io
    redirect_stdout(io) do
        println("Source ", pathof(HybridPlasmaPIC), " rank ", rank, " / 4")
        println("Testing mpi/pencil_collisional_hybrid")
        @testset "mpi/pencil_collisional_hybrid" begin
            sandbox = @eval Main module MPISuite1 end
            Base.include(sandbox, joinpath(pwd(), "test/mpi/pencil_collisional_hybrid.jl"))
        end
        println("peak=", Sys.maxrss())
    end
end
