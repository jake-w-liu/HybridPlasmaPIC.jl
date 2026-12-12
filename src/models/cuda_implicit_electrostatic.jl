"""
    CUDAImplicitElectrostaticStepper <: AbstractIntegrator

Resident longitudinal periodic Vlasov–Ampère integrator with synchronous
particle and electric endpoints. Construct after loading CUDA.
"""
abstract type CUDAImplicitElectrostaticStepper <: AbstractIntegrator end

cuda_implicit_electrostatic_stepper(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_implicit_electrostatic_stepper)
cuda_implicit_electrostatic_host_snapshot(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_implicit_electrostatic_host_snapshot)
cuda_implicit_electrostatic_host_diagnostics(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_implicit_electrostatic_host_diagnostics)
_validate_checkpoint_state(s, st::CUDAImplicitElectrostaticStepper) =
    _extension_missing(:cuda, :_validate_checkpoint_state)
