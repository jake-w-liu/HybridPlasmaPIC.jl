"""
    CUDAYeeEMStepper <: AbstractIntegrator

Backend-independent dispatch boundary for periodic resident CUDA Yee fields.
Use `cuda_yee_em_stepper` with populations for electromagnetic PIC or omit
them for the transverse Maxwell vacuum.
"""
abstract type CUDAYeeEMStepper <: AbstractIntegrator end

cuda_yee_em_stepper(args...; kwargs...) = _extension_missing(:cuda, :cuda_yee_em_stepper)
cuda_yee_em_host_snapshot(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_yee_em_host_snapshot)
cuda_yee_em_host_diagnostics(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_yee_em_host_diagnostics)
_validate_checkpoint_state(s, st::CUDAYeeEMStepper) =
    _extension_missing(:cuda, :_validate_checkpoint_state)
