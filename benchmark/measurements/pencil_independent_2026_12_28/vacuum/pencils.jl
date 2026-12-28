import MPI, PencilFFTs, PencilArrays
MPI.Initialized() || MPI.Init()
const COMM = MPI.COMM_WORLD
const rank = Int(MPI.Comm_rank(COMM))
const ranks = Int(MPI.Comm_size(COMM))
largest(x) = MPI.Allreduce(x, max, COMM)
total(x) = MPI.Allreduce(x, +, COMM)
const fieldview = PencilArrays.global_view
include("coupled.jl")
build(g, ps; kwargs...) = distributed_implicit_empic(g, ps; kwargs...)
include("probe_vacuum.jl")
probe_vacuum(distributed_fourier_grid((3, 3, 3), (3.0, 3.0, 3.0); process_grid = (ranks, 1)))
@testset "Plane reduction rank $rank" begin
    exercise(distributed_fourier_grid(N, L; process_grid = (ranks, 1)))
end
MPI.Barrier(COMM)
