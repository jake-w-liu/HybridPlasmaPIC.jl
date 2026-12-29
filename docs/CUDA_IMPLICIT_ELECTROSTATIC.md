# CUDA implicit longitudinal electrostatic PIC

Use `cuda_implicit_electrostatic_stepper(n, L, populations; dt)` after loading
CUDA. Supply an ordered vector of ordinary D1 `Float64` CUDA DeviceMemory
`ParticleSet` objects on one device. The periodic grid has at least five nodes
and a represented spacing `dx = L/n` that tiles `L` exactly. Each population
can have signed or zero charge, positive mass, and nonnegative marker weights.
Particles of zero weight still follow the force for their species.

The state binds the particle storage. Initialize it with `init!(st)` and
advance with `step!(st)`. The solver owns the bound particle contents during
integration and may recycle their CUDA buffers. At every published step, the
longitudinal electric field, positions and all three velocity components
represent the same integer time. The two transverse velocities are constant.
The optional `background_charge` is a fixed uniform charge density, and
`mean_electric` sets the initial longitudinal electric mean. Initialization
uses a resident prefix sum for Gauss's law and verifies the full,
unprojected charge, including its mean. The solver also sums the
initial electric field in signed integer bins. A nonzero prescribed
mean must retain its sign in the stored field. The mean error must
be at most `atol + rtol * max(1, abs(mean_electric))`. This check
also applies to the first opening on restart.

[Charge and face impulse assembly](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/current/README.md#electrostatic-cancellation)
carry a second word and directed
bounds on the remaining error across particle populations. This
prevents a pair of large opposing streams from erasing a resolved
background or current. The solver keeps the original ordered sum when
its error in `dx * rho` or the face impulse is bounded by both the
configured local tolerance and 16 machine epsilons times the larger
of one and the absolute scaled sum. Otherwise it checks a corrected
sum against both limits. An unresolved sum rejects the operation.
The checks apply to the represented shape contributions. Earlier
schema 1 records must reproduce their original closing state and work
after these checks.

## Coupled midpoint

For an opening particle velocity \(v^0\) and trial \(v^1\), advance the trial
position using \(\Delta t(v^0+v^1)/2\). A trial displacement must stay below
half a cell, including when it crosses the periodic seam. The admitted path
can meet one nearest-node TSC chart boundary. Its two pieces give linear
face basis averages \(F_{p,j}\) with identical coefficients for the gathered
midpoint electric field \(\mathcal E_p\) and the face impulse \(I_j\):

```text
E_mid[j]        = (E0[j] + E1[j]) / 2
E_orbit[p]      = sum_j F[p,j] E_mid[j]
v1[p] - v0[p]  = dt (q[p]/m[p]) E_orbit[p]
I[j]            = sum_p q[p] weight[p] (path_displacement[p]/dx) F[p,j]
E1[j] - E0[j]  = -I[j]
```

The impulse uses the represented endpoint charts as its distance. The
derivative of the nodal TSC representation is the signed difference of
the adjacent linear face functions. This pairs the oriented impulse with
the change in deposited charge. The face difference is `I[j] - I[j-1]`.
The Ampère update evolves every face, including the uniform current mode.
There is no repeated Poisson solve during stepping.

A bounded Picard iteration solves the represented velocity and Ampère rows
together. Each residual is checked against `atol + rtol * scale`, with a
unit minimum for the global velocity or electric scale. Final acceptance
also checks charge continuity and Gauss using separate local scales based
on the magnitudes of the terms in each row. The solver retains
the rounded residuals for replay and checks both balances again with
directed rounding on the stored fields, densities and impulses.
This includes the initial Gauss check, where a rounded
[spacing product](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/current/interval/README.md#electrostatic-spacing-product)
can conceal a nonzero defect. A periodic neutrality check
uses the enclosed charge scale. The uniform electric field and uniform
current cannot increase these physical constraint tolerances. The defaults are
`atol=1e-13`, `rtol=1e-11`, and `max_iterations=48`. A failed convergence,
orbit or numeric check leaves accepted fields, particles, receipts and time
unchanged. A zero-duration call checks the bound state and leaves it in
the same phase. The nonlinear iteration uses a fixed positive timestep.
It does not provide an unconditional convergence bound or adaptive retries.

The orbit, charge, impulse, field and trial reductions use CUDA storage.
One sort by opening chart and population row per population supplies a
fixed assembly order. Each face or node visits only the chart bins with
stencil support. A status record and scalar reductions cross to the host
during advancement. Assembly performance can depend on how evenly markers
occupy chart bins.

## Work and restart

`cuda_implicit_electrostatic_host_diagnostics(st)` reports normalized
residuals and the most recent signed work. The reported kinetic change uses
the longitudinal midpoint velocity times its momentum change. The particle
force work uses the represented drift distance. Path work instead uses the
represented chart distance. Grid work pairs the assembled impulse with
the midpoint electric field, and field energy change pairs the electric
increment with the same midpoint. The five signed totals are the exact
rationals of the rounded device reductions. The reported particle,
coordinate, assembly and field defects sum to the recorded particle plus
field energy change. The differences reflect represented arithmetic and
the nonlinear tolerance.

`cuda_implicit_electrostatic_host_snapshot(st)`, `save_checkpoint`, and
`archive_run` explicitly copy the fields and particles to the host.
The dedicated schema records the integer-time boundary and the immediately
preceding longitudinal particle and field endpoints. Before replacing a
file, both writers reconstruct the seed or rerun the latest nonlinear
interval in the candidate arrays. Loading repeats those checks before any
destination changes. At step one it also reconstructs the opening
electric field from the initial particle positions and prescribed mean.
A [uniform shift](../benchmark/measurements/cuda_implicit_electrostatic_origin_2026_12_27/README.md)
leaves the Gauss residual unchanged, so the reader checks the full field.
It checks the closing particles, fields,
current impulse, solver residuals and work against the saved witness.
The opening charge is checked within the physical residual tolerance
because its original deposition used the preceding interval's chart order.
The latest results are compared bitwise for floating values, so restart
requires device arithmetic and reduction behavior that reproduces that
witness. The payload makes no claim about trajectories preceding the stored
opening endpoint.

The supported model is periodic longitudinal D1/3V Vlasov–Ampère. Magnetic
or transverse electromagnetic evolution, nonperiodic material boundaries,
large-displacement orbit quadrature, multiple devices, and Metal
are outside this implementation.
