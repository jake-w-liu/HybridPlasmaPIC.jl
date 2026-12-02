"""
    MetalMaxwellVacuum

Resident periodic 1D Metal Maxwell state with synchronized Float32 transverse
fields. Construct it using `metal_maxwell_vacuum`.
"""
abstract type MetalMaxwellVacuum end

metal_maxwell_vacuum(args...; kwargs...) =
    _extension_missing(:metal, :metal_maxwell_vacuum)
metal_maxwell_vacuum_host_snapshot(args...; kwargs...) =
    _extension_missing(:metal, :metal_maxwell_vacuum_host_snapshot)
metal_maxwell_vacuum_host_diagnostics(args...; kwargs...) =
    _extension_missing(:metal, :metal_maxwell_vacuum_host_diagnostics)
