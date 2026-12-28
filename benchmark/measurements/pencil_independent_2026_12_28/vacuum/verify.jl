using HybridPlasmaPIC, LinearAlgebra, FFTW, Test
import MPI, PencilArrays, PencilFFTs
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
ensure_mpi_initialized!()
rank = Int(MPI.Comm_rank(MPI.COMM_WORLD))
ranks = Int(MPI.Comm_size(MPI.COMM_WORLD))
include("vacuum_tests.jl")
@testset "vacuum scales on rank $rank" begin
    @test VERSION == v"1.13.5" && Threads.nthreads() == BLAS.get_num_threads() == 1
    for T in (Float32, Float64)
        n = (3, 5, 5)
        g = FourierGrid(n, T.(n))
        s(ps; kwargs...) = ImplicitEMPICStepper(g, CIC(), ps; kwargs...)
        check_vacuum_scales(T, s, true)
        grid = distributed_fourier_grid(n, T.(n); process_grid = (ranks, 1))
        p(ps; kwargs...) = distributed_implicit_empic(grid, ps; kwargs...)
        check_vacuum_scales(T, p, rank == 0)
        rank == 0 && println((; T, peak = Sys.maxrss()))
        flush(stdout)
    end
end
MPI.Barrier(MPI.COMM_WORLD)
