"""
    CUDAAxialOpenHall <: AbstractIntegrator

Backend-free dispatch boundary for resident axial, perpendicular open Hall PIC.
Load CUDA and use `cuda_axial_open_hall` to construct the solver.
"""
abstract type CUDAAxialOpenHall <: AbstractIntegrator end

cuda_axial_open_hall(args...; kwargs...) = _extension_missing(:cuda, :cuda_axial_open_hall)
cuda_axial_open_hall_host_snapshot(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_axial_open_hall_host_snapshot)

"""
    cuda_axial_open_hall_host_diagnostics(stepper)

Read the accepted step and species counts, the latest and cumulative field
and ion work, and the optional finite-source receipts without transferring
field or particle arrays.
"""
cuda_axial_open_hall_host_diagnostics(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_axial_open_hall_host_diagnostics)
