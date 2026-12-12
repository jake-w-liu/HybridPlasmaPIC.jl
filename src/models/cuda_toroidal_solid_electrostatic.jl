"""Dispatch boundary for resident CUDA electrostatics on a solid torus."""
abstract type CUDAToroidalSolidElectrostatic <: AbstractIntegrator end

cuda_toroidal_solid_electrostatic_stepper(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_toroidal_solid_electrostatic_stepper)

cuda_toroidal_solid_electrostatic_host_snapshot(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_toroidal_solid_electrostatic_host_snapshot)

cuda_toroidal_solid_electrostatic_host_diagnostics(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_toroidal_solid_electrostatic_host_diagnostics)
