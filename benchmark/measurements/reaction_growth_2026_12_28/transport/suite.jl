using HybridPlasmaPIC, Test, MPI, PencilFFTs, PencilArrays
ensure_mpi_initialized!()
rank = mpi_comm_rank()
ENV["PMI_RANK"] = string(rank)
include(joinpath(pwd(), "test/support/TestSupport.jl"))
logdir = mkpath(abspath(popfirst!(ARGS)))
id = popfirst!(ARGS)
open(joinpath(logdir, "$id-$rank.log"), "w") do io
    redirect_stdout(io) do
        println(
            "Source ",
            pathof(HybridPlasmaPIC),
            " rank ",
            rank,
            " / ",
            MPI.Comm_size(MPI.COMM_WORLD),
        )
        for (i, name) in enumerate(ARGS)
            println("Testing $name")
            @testset "$name" begin
                idname = Symbol("MPISuite", i)
                sandbox = @eval Main module $idname end
                Base.include(sandbox, joinpath(pwd(), "test", name * ".jl"))
            end
            println("peak=", Sys.maxrss())
            flush(stdout)
        end
    end
end
