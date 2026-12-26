"""
    CUDAHybridStepper <: AbstractIntegrator

Backend-free dispatch boundary for the optional resident CUDA periodic hybrid.
Construct it with `cuda_hybrid_stepper` after importing CUDA. The extension owns
the concrete storage, kernels and plans. Use Float32 or Float64 particles in
D1–3/3V with NGP, CIC, TSC or PCS. For `EvolvingElectrons`, `ConductingElectrons` or
`FieldAlignedConductingElectrons` provide initial device pressure through `pe`
or start cold. Cartesian heat transport uses the spectral operator and ideal Ohm.
Isothermal and quadratic
closures also permit hyperresistivity and Ohmic resistivity. Select `species_drag = :charge_weighted`
for Cartesian mixtures with positive resistivity. Additional
closure families use the specialized D1 Float64 CIC/TSC implementation.
"""
abstract type CUDAHybridStepper <: AbstractIntegrator end

cuda_hybrid_stepper(args...; kwargs...) = _extension_missing(:cuda, :cuda_hybrid_stepper)
cuda_hybrid_host_snapshot(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_hybrid_host_snapshot)
cuda_hybrid_host_diagnostics(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_hybrid_host_diagnostics)
_validate_checkpoint_state(s, st::CUDAHybridStepper) =
    _extension_missing(:cuda, :_validate_checkpoint_state)
