"""
    MetalHybridStepper <: AbstractIntegrator

Dispatch boundary for the periodic resident Metal D1/3V isothermal hybrid.
Construct it using `metal_hybrid_stepper` with private Metal particle populations.
"""
abstract type MetalHybridStepper <: AbstractIntegrator end

metal_hybrid_stepper(args...; kwargs...) = _extension_missing(:metal, :metal_hybrid_stepper)
metal_hybrid_host_snapshot(args...; kwargs...) =
    _extension_missing(:metal, :metal_hybrid_host_snapshot)
metal_hybrid_host_diagnostics(args...; kwargs...) =
    _extension_missing(:metal, :metal_hybrid_host_diagnostics)
