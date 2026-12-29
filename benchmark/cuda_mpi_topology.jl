# Launch only with two MPI ranks deliberately sharing a single visible GPU.
using HybridPlasmaPIC, Test
import MPI, CUDA

ensure_mpi_initialized!()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)
MPI.Comm_size(comm) == 2 || error("Launch with exactly two MPI ranks")
CUDA.functional() || error("A physical CUDA device is required")
CUDA.allowscalar(false)
dev = only(collect(CUDA.devices()))
parent = string(CUDA.parent_uuid(dev))
shared = MPI.Comm_split_type(comm, MPI.COMM_TYPE_SHARED, rank)
try
    MPI.Comm_size(shared) == 2 || error("This control requires two ranks on one node")
    MPI.bcast(parent, 0, shared) == parent || error("Use one physical GPU on this node")
finally
    MPI.free(shared)
end

ctx, stream = CUDA.context(), CUDA.stream()
@testset "Duplicate parent GPU rejection on rank $rank in $T" for T in (Float64, Float32)
    ps = ParticleSet{1,T}(1; q = -1, m = 1)
    ps.x[1][1] = 4.0 * rank + 0.25
    ps.id[1] = rank + 1
    for shape in (CIC(), TSC()), migration in (:neighbor, :arbitrary)
        @test_throws "distinct physical GPU" cuda_mpi_electrostatic_stepper(
            (8,),
            (T(8),),
            [ps];
            dt = 1 / 16,
            background_charge = 0.25,
            shape,
            migration,
        )
        @test CUDA.context() == ctx
        @test CUDA.stream() == stream
        @test ps.x[1][1] == 4.0 * rank + 0.25
        probe = CUDA.CuArray{T,1,CUDA.DeviceMemory}(T[rank, 1])
        @test MPI.Allreduce(sum(probe), +, comm) == 3.0
    end
end
