"""
    CUDAAdaptiveMaxwellStepper <: CUDAYeeEMStepper

Dispatch boundary for resident CUDA adaptive Yee Maxwell integrators.
Construct the source-free multirate solver with `cuda_adaptive_maxwell_multirate`.
"""
abstract type CUDAAdaptiveMaxwellStepper <: CUDAYeeEMStepper end

cuda_adaptive_maxwell_multirate(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_adaptive_maxwell_multirate)
cuda_adaptive_maxwell_snapshot(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_adaptive_maxwell_snapshot)
