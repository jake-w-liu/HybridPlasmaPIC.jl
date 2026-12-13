"""
    CUDAAxialOpenHall <: AbstractIntegrator

Backend-free dispatch boundary for resident axial Open Hall PIC.
Load CUDA and use `cuda_axial_open_hall` to construct the solver.
"""
abstract type CUDAAxialOpenHall <: AbstractIntegrator end

_validate_checkpoint_state(saved, st::CUDAAxialOpenHall) =
    _extension_missing(:cuda, :_validate_checkpoint_state)

"""
    cuda_axial_open_hall(n, L, model, species; dt, ion_boundary=(:specular, :specular), kwargs...)

Construct a resident axial Open Hall PIC solver on one CUDA device. Select
`:specular` or `:absorbing` independently at each axial ion face. Pass finite
cold reservoirs through the optional `sources` keyword. A constant nonzero
`guide_field` enables transverse Hall induction with fixed left and right
`hall_electric_faces` traces, zero by default.
"""
cuda_axial_open_hall(args...; kwargs...) = _extension_missing(:cuda, :cuda_axial_open_hall)
cuda_axial_open_hall_host_snapshot(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_axial_open_hall_host_snapshot)

"""
    cuda_axial_open_hall_host_diagnostics(stepper)

Read the accepted step and species counts, the latest and cumulative field
and ion work, and optional finite-source and absorbing-face receipts without
transferring field or particle arrays.
"""
cuda_axial_open_hall_host_diagnostics(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_axial_open_hall_host_diagnostics)
