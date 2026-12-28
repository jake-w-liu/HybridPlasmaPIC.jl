include("base.jl")
using MPI, PencilArrays, PencilFFTs
ensure_mpi_initialized!()
include("dense.jl")
rank = MPI.Comm_rank(MPI.COMM_WORLD)
ranks = MPI.Comm_size(MPI.COMM_WORLD)
@assert ranks in (2, 4, 8)
signal("layout ", (rank, MPI.Comm_size(MPI.COMM_WORLD)))
@testset "exact homogeneous Vlasov-Maxwell reduction on pencils" begin
    n = ranks == 8 ? (3, 5, 5) : (3, 5, 3)
    grid = distributed_fourier_grid(n, n .* (0.5, 0.25, 0.5); process_grid = (2, ranks ÷ 2))
    for scale in (1 // 1, 1 // 64)
        dense_case(
            :spectral,
            n,
            (1, 1);
            distributed = true,
            grid,
            rank,
            scale,
            sum_all = x -> MPI.Allreduce(x, +, MPI.COMM_WORLD),
            reduce = x -> MPI.Allreduce(x, max, MPI.COMM_WORLD),
        )
    end
end
MPI.Barrier(MPI.COMM_WORLD)
