"""
    MetalElectrostaticStepper <: AbstractIntegrator

Backend-independent dispatch boundary for the resident periodic Metal
electrostatic PIC solver. Construct it using `metal_electrostatic_stepper`.
"""
abstract type MetalElectrostaticStepper <: AbstractIntegrator end

metal_electrostatic_stepper(args...; kwargs...) =
    _extension_missing(:metal, :metal_electrostatic_stepper)
metal_electrostatic_host_snapshot(args...; kwargs...) =
    _extension_missing(:metal, :metal_electrostatic_host_snapshot)
metal_electrostatic_host_diagnostics(args...; kwargs...) =
    _extension_missing(:metal, :metal_electrostatic_host_diagnostics)
_validate_checkpoint_state(s, st::MetalElectrostaticStepper) =
    _extension_missing(:metal, :_validate_checkpoint_state)
