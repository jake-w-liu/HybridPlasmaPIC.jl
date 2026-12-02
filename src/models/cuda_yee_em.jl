"""
    CUDAYeeEMStepper <: AbstractIntegrator

Backend-independent dispatch boundary for the optional periodic resident CUDA
Yee electromagnetic PIC solver. Construct it using `cuda_yee_em_stepper`.
"""
abstract type CUDAYeeEMStepper <: AbstractIntegrator end

cuda_yee_em_stepper(args...; kwargs...) = _extension_missing(:cuda, :cuda_yee_em_stepper)
cuda_yee_em_host_snapshot(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_yee_em_host_snapshot)
cuda_yee_em_host_diagnostics(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_yee_em_host_diagnostics)
_validate_checkpoint_state(s, st::CUDAYeeEMStepper) =
    _extension_missing(:cuda, :_validate_checkpoint_state)
