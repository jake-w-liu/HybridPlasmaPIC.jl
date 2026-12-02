"""
    MetalYeeEMStepper <: AbstractIntegrator

Resident periodic Float32 1D/3V electromagnetic Yee PIC state. Construct it
using `metal_yee_em_stepper` with private Metal particle populations.
"""
abstract type MetalYeeEMStepper <: AbstractIntegrator end

metal_yee_em_stepper(args...; kwargs...) = _extension_missing(:metal, :metal_yee_em_stepper)
metal_yee_em_host_snapshot(args...; kwargs...) =
    _extension_missing(:metal, :metal_yee_em_host_snapshot)
metal_yee_em_host_diagnostics(args...; kwargs...) =
    _extension_missing(:metal, :metal_yee_em_host_diagnostics)
