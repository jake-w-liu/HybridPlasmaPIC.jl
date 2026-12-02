"""
    CUDAElectrostaticStepper <: AbstractIntegrator

Dispatch boundary for the optional resident CUDA periodic electrostatic solver.
Construct a concrete state with `cuda_electrostatic_stepper` after importing CUDA.
"""
abstract type CUDAElectrostaticStepper <: AbstractIntegrator end

cuda_electrostatic_stepper(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_electrostatic_stepper)
cuda_electrostatic_host_snapshot(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_electrostatic_host_snapshot)
cuda_electrostatic_host_diagnostics(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_electrostatic_host_diagnostics)
_validate_checkpoint_state(s, st::CUDAElectrostaticStepper) =
    _extension_missing(:cuda, :_validate_checkpoint_state)
