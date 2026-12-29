"""
    CUDAYeeEMStepper <: AbstractIntegrator

Backend-independent dispatch boundary for resident CUDA Yee fields.
Use `cuda_yee_em_stepper` with populations for electromagnetic PIC or omit
them for the transverse Maxwell vacuum. Use `cuda_yee_pec_em_stepper` for
charged particle/field evolution between stationary conducting plates.
Periodic D1 classical PIC accepts Float32 and Float64 fields and particles.
Both Float64 particle models accept `relativistic=true` with physical velocities.
In the cavity, pass `implicit=(atol=1e-13, rtol=1e-13, max_iterations=64)`
to solve the coupled midpoint equations with specular trajectories.
"""
abstract type CUDAYeeEMStepper <: AbstractIntegrator end

cuda_yee_em_stepper(args...; kwargs...) = _extension_missing(:cuda, :cuda_yee_em_stepper)
cuda_yee_pec_em_stepper(args...; kwargs...) = _extension_missing(:cuda, :cuda_yee_pec_em_stepper)
cuda_yee_em_host_snapshot(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_yee_em_host_snapshot)
cuda_yee_em_host_diagnostics(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_yee_em_host_diagnostics)
_validate_checkpoint_state(s, st::CUDAYeeEMStepper) =
    _extension_missing(:cuda, :_validate_checkpoint_state)
