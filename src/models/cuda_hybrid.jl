"""
    CUDAHybridStepper <: AbstractIntegrator

Backend-free dispatch boundary for the optional resident CUDA periodic hybrid.
Construct it with `cuda_hybrid_stepper` after importing CUDA. The extension owns
the concrete storage, kernels and plans. Use Float32 or Float64 particles in
D1–3/3V with NGP, CIC, TSC or PCS. On Float32 grids, select
`particle_coordinates=:compensated` to carry Float64 displacement
remainders through drifts, scatter and gather while retaining the
Float32 particle and field arrays. For `PolytropicElectrons` supply
`polytropic_power=:scaled` to use an exponent in (1, 3]. Without that
keyword only the quadratic exponent is supported. Provide initial device pressure through
`pe` for evolving scalar pressure or start cold. On Cartesian grids
`TransportElectrons` adds Ohmic heating at every magnetic stage for a
single ion species with positive η and zero ηH. Its ideal limit uses
the same update as `EvolvingElectrons`. Cartesian spectral heat uses
ideal Ohm with `ConductingElectrons`, `FieldAlignedConductingElectrons`,
`FluxLimitedConductingElectrons`, `FieldAlignedFluxLimitedConductingElectrons`
or `FieldAlignedSpitzerConductingElectrons`. Harmonic caps include the
out-of-plane components of the field-aligned flux. For constant
`ConductingElectrons` and `FieldAlignedConductingElectrons`, select
`heat_operator = :paired_faces` to use conservative nearest-face
differences for heat and spectral derivatives for the other terms. Algebraic
`CGLElectrons` takes a device magnetic seed, recomputes the pressure
tensor at every RK4 stage and requires ideal Ohm coefficients.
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
