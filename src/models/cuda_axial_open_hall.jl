"""
    CUDAAxialOpenHall <: AbstractIntegrator

Backend-free dispatch boundary for resident axial, perpendicular open Hall PIC.
Load CUDA and use `cuda_axial_open_hall` to construct the solver.
"""
abstract type CUDAAxialOpenHall <: AbstractIntegrator end

cuda_axial_open_hall(args...; kwargs...) = _extension_missing(:cuda, :cuda_axial_open_hall)
cuda_axial_open_hall_host_snapshot(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_axial_open_hall_host_snapshot)
