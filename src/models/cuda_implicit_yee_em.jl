"""
    CUDAImplicitYeeEMPICStepper <: AbstractIntegrator

Synchronous, coupled D1/3V Yee Maxwell and particle midpoint integrator on
one NVIDIA device. Construct with [`cuda_implicit_yee_em_stepper`](@ref).
"""
abstract type CUDAImplicitYeeEMPICStepper <: AbstractIntegrator end

"""
    cuda_implicit_yee_em_stepper((n,), (L,), species; dt, variable_dt=false, max_crossings=0, max_periods=1, c=1,
        kinematics=:nonrelativistic, background_charge=0, mean_electric_x=0, E=nothing, B=nothing,
        atol=1e-13, rtol=1e-11, max_iterations=48, response_frequency=nothing)

Bind periodic Float64 CUDA particles, signed charge, constant longitudinal
magnetic field and both transverse Maxwell polarizations. The PCS node and
quadratic face weights correspond to a triangular cloud of half-width L/n.
The stationary `background_charge` density may be a scalar or a vector
of n nodal Float64 values in CUDA DeviceMemory. The solver takes a private
copy of a supplied profile. Total periodic charge must be neutral.
Call `init!` to enforce initial Gauss and `step!` to solve each full interval.
With `kinematics=:relativistic`, store proper velocity `p/m` in the three
particle velocity arrays, as in the CPU implicit model. The step uses
the discrete kinetic-energy gradient for motion and current.
With `variable_dt=true`, each `step!(st; dt=h)` uses its own positive interval.
Omitting the keyword uses the constructor duration. Zero leaves the state unchanged.
By default each trial drift must be strictly shorter than half a cell.
Choose `max_crossings=K` with `1 ≤ K ≤ n` to integrate up to K chart crossings
and at most one full period per trial using ordered PCS current and gather.
For multiple windings choose `max_periods=P` with P > 1 and leave
`max_crossings` at zero. A trial can then travel up to P periods in either
direction. The product nP must fit the device grid index limit.
The default iteration uses Picard substitution. To solve the local magnetic
rotation in each prediction, set `response_frequency=0`. A positive angular
frequency adds a cold plasma response estimate to that preconditioner.
Every accepted step still satisfies the original coupled residual tests.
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
