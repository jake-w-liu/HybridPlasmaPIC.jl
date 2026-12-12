"""
    CUDASlabGyrokineticPIC <: AbstractIntegrator

Dispatch boundary for a resident CUDA full-f slab gyrokinetic simulation.
Construct it with `cuda_slab_gyrokinetic_pic` and download a detached
synchronized state with `cuda_slab_gyrokinetic_snapshot`.
"""
abstract type CUDASlabGyrokineticPIC <: AbstractIntegrator end

cuda_slab_gyrokinetic_pic(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_slab_gyrokinetic_pic)
cuda_slab_gyrokinetic_snapshot(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_slab_gyrokinetic_snapshot)
_validate_checkpoint_state(saved, st::CUDASlabGyrokineticPIC) =
    _extension_missing(:cuda, :_validate_checkpoint_state)
