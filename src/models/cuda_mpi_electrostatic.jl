"""
    CUDAMPIElectrostaticStepper <: AbstractIntegrator

Dispatch boundary for the resident MPI/CUDA slab electrostatic solver.
Construct a collective state using `cuda_mpi_electrostatic_stepper`.
"""
abstract type CUDAMPIElectrostaticStepper <: AbstractIntegrator end

cuda_mpi_electrostatic_stepper(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_mpi_electrostatic_stepper)
cuda_mpi_electrostatic_host_snapshot(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_mpi_electrostatic_host_snapshot)
cuda_mpi_electrostatic_diagnostics(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_mpi_electrostatic_diagnostics)
cuda_mpi_electrostatic_rebalance!(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_mpi_electrostatic_rebalance!)
