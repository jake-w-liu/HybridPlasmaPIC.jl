"""
    CUDAImplicitYeeEMPICStepper <: AbstractIntegrator

Synchronous, coupled D1/3V Yee Maxwell and particle midpoint integrator on
one NVIDIA device. Construct with [`cuda_implicit_yee_em_stepper`](@ref).
"""
abstract type CUDAImplicitYeeEMPICStepper <: AbstractIntegrator end

"""
    cuda_implicit_yee_em_stepper((n,), (L,), species; dt, c=1,
        background_charge=0, mean_electric_x=0, E=nothing, B=nothing,
        atol=1e-13, rtol=1e-11, max_iterations=48)

Bind periodic Float64 CUDA particles, signed charge, constant longitudinal
magnetic field and both transverse Maxwell polarizations. The PCS node and
quadratic face weights correspond to a triangular cloud of half-width L/n.
Call `init!` to enforce initial Gauss and `step!` to solve each full interval.
See `docs/CUDA_IMPLICIT_YEE_EM.md` for the orbit and nonlinear solve limits.
"""
cuda_implicit_yee_em_stepper(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_implicit_yee_em_stepper)
cuda_implicit_yee_em_host_snapshot(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_implicit_yee_em_host_snapshot)
cuda_implicit_yee_em_host_diagnostics(args...; kwargs...) =
    _extension_missing(:cuda, :cuda_implicit_yee_em_host_diagnostics)
_validate_checkpoint_state(s, st::CUDAImplicitYeeEMPICStepper) =
    _extension_missing(:cuda, :_validate_checkpoint_state)
