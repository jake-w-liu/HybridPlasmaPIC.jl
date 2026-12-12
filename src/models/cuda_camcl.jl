"""Dispatch boundary for a resident CUDA current-advance/cyclic-leapfrog hybrid stepper."""
abstract type CUDACAMCLStepper <: AbstractIntegrator end

cuda_camcl_stepper(args...; kwargs...) = _extension_missing(:cuda, :cuda_camcl_stepper)
cuda_camcl_host_snapshot(args...; kwargs...) = _extension_missing(:cuda, :cuda_camcl_host_snapshot)
cuda_camcl_host_diagnostics(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_camcl_host_diagnostics)
