"""
    CUDAImplicitEMPICStepper <: AbstractIntegrator

Periodic, collocated spectral electromagnetic PIC on one NVIDIA device.
See [`cuda_implicit_empic`](@ref).
"""
abstract type CUDAImplicitEMPICStepper <: AbstractIntegrator end

"""
    cuda_implicit_empic(n, L, species; dt, variable_dt=false, n_sub=1, c=1, shape=CIC(),
                        background_charge=0, mobile=nothing, E=nothing, B=nothing,
                        max_iterations=40, nonlinear_atol=64eps(T),
                        constraint_atol=256eps(T))

Solve the spectral midpoint equations on an odd periodic grid of one
to three dimensions with three velocity components. The length tuple
sets the storage precision, Float32 or Float64. Supply CUDA DeviceMemory
particles and optional three-component device field seeds. A false
entry in `mobile` includes only that population's stationary charge.
The initial projection retains the mean electric and magnetic fields.

Use `init!` before `step!`. With `variable_dt=true`, `step!(st; dt=h)`
uses a prescribed positive interval in the mesh precision. Omitting the
keyword uses the constructor interval. A zero interval checks the live
state without advancing. Initialization and restore bind marker weights,
IDs and tags until the next initialization or restore.

A positive integer `n_sub` selects equal coupled particle and field
substeps. The default is one. Each solve uses the represented duration
`dt / n_sub` and a fresh iteration budget. A positive call publishes
only after all solves pass. The clock adds each substep separately
and the counter advances once. The currents, work and solve report
cover the final substep. Checkpoints replay the entire last call.

Each iteration eliminates the Maxwell unknowns in Fourier space
and updates the velocity trial with a Boris
kick at the orbit midpoint. The fixed point requires a sufficiently
small positive interval. A failed solve leaves the previous state
available. Both absolute tolerances apply in the supplied units.
"""
cuda_implicit_empic(args...; kwargs...) = _extension_missing(:cuda, :cuda_implicit_empic)
cuda_implicit_em_host_snapshot(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_implicit_em_host_snapshot)
cuda_implicit_em_host_diagnostics(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_implicit_em_host_diagnostics)
_validate_checkpoint_state(s, st::CUDAImplicitEMPICStepper) =
    _extension_missing(:cuda, :_validate_checkpoint_state)
