using HybridPlasmaPIC, Test, MPI, PencilFFTs, PencilArrays, MPIPreferences, LinearAlgebra
ensure_mpi_initialized!()
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() BLAS.get_num_threads() MPIPreferences.binary MPI.Get_library_version() MPI.Comm_size(
    MPI.COMM_WORLD,
)
@show Base.pkgversion.((MPI, PencilFFTs, PencilArrays))
include(joinpath(pwd(), "benchmark/measurements/implicit_history_2026_12_28/suite.jl"))
