# Resident Metal Yee electromagnetic PIC

`metal_yee_em_stepper` evolves signed, nonrelativistic kinetic particles and
their electromagnetic fields on a periodic one-dimensional Float32 Yee grid on
an Apple GPU (Metal extension). Particles carry three velocity components.
Units use `ε₀ = 1` and `μ₀ = 1/c²`.

```julia
using HybridPlasmaPIC
import Metal

grid = YeeGrid((128,), (1.0f0,); boundaries = (:periodic,))
# populations: ordered D1 Float32 ParticleSet objects with private Metal
# arrays on the task device.
st = metal_yee_em_stepper(grid, populations; dt = 0.002f0, Bx = 0.1f0)
step!(st)
budget = metal_yee_em_host_diagnostics(st)
save_checkpoint("metal-yee.jls", st)
```

```julia
metal_yee_em_stepper(g::YeeGrid{1,Float32}, species; dt, c=1, shape=CIC(),
                     background_charge=0, mean_electric_x=0, Bx=0,
                     E=nothing, B=nothing, subcycles=1)
```

- `E = (Ey, Ez)` and `B = (By, Bz)` are optional transverse seeds (CPU or
  private Metal Float32 vectors; omitted pairs are zero). The constructor
  copies them.
- `Bx` is a fixed uniform axial field.
- `shape` is `CIC()`, `TSC()` or `PCS()`.
- `background_charge` is a uniform charge that carries no current.
- `mean_electric_x` sets the uniform part of the initial `Ex`.

The state exposes `fields.E = (Ex, Ey, Ez)`, `fields.B = (By, Bz)` and
`fields.rho`. A step or restore rebinds device buffers, so refetch fields and
particle leaves afterwards. Concurrent direct field or particle edits are
unsupported.

## Synchronized motion and current

Each step is kick-drift-kick. The first Boris half-kick gathers the
integer-time fields; the half-kick coefficient `q h/(4m)` is rounded once to
Float32. Particles drift with the half-kicked velocity and deposit current
along the represented path. The field step follows, then the second half-kick
uses the new positions and fields.

**CIC.** `Ey`, `Ez` use nodal linear interpolation; `Ex`, `By`, `Bz` use the
owning cell's face. A drift must be shorter than half a cell, and a path that
crosses a face (including the periodic seam) is split there. For a segment in
one cell with fractional endpoints `a, b`, particle charge `Q = q w` and
duration fraction `τ`:

```text
longitudinal face impulse   Ix = Q (b - a)
transverse node impulses    Q h (vy, vz) τ / dx  × weights (1 - (a+b)/2, (a+b)/2)
```

A stationary particle uses `τ = 1`. In exact arithmetic this satisfies
`rho_new - rho_old + (Ix[i] - Ix[i-1])/dx = 0`.

**TSC.** On a nearest-node chart with displacement `δ ∈ [-1/2, 1/2)`, the
nodal weights are `(1/2)(1/2-δ)²`, `3/4-δ²`, `(1/2)(1/2+δ)²`; face gathers for
`Ex`, `By`, `Bz` use `1/2-δ` and `1/2+δ`. Chart rules and ties follow
[Metal electrostatic PIC](METAL_ELECTROSTATIC.md). A drift covers at most two
chart segments. The longitudinal impulse is the signed integral of each linear
face weight, which gives the same continuity identity. The transverse impulse
on an outer node is `(a² + ab + b²)/6` times the duration fraction, where `a`,
`b` are that node's face weights at the segment ends; the centre node takes
the remainder.

**PCS.** The floor chart has four cubic node weights and three quadratic
face weights. Charge and transverse electric gathers use the node weights.
Longitudinal electric and transverse magnetic gathers use the face weights.
Each node derivative is its preceding face weight minus its following
face weight. The normalized Simpson rule integrates both sets of
polynomials exactly within a chart in exact arithmetic. Longitudinal
impulses use the signed sweep and transverse impulses use the piece
duration fraction. The two chart representations match at a shared node,
including the periodic seam. The formulas are shared with the
[CUDA PCS coupling](CUDA_YEE_ELECTROMAGNETIC.md#pcs-trajectory-coupling).

## Field advance

The initial `Ex` comes from a device Gauss solve with the mean charge removed,
plus `mean_electric_x`. Each step then updates `Ex_new = Ex_old - Ix` with the
full longitudinal impulse. The transverse fields use the same magnetic
half-kicks and curl as the [Metal vacuum solver](METAL_MAXWELL_VACUUM.md), and
the electric stage subtracts the transverse impulses. `dt` must satisfy the
Yee CFL conditions of that solver. These conditions do not resolve plasma
oscillations or particle motion.

Everything stays on the device. One status scalar is read per step. A
nonfinite or subnormal value, lost nonzero arithmetic or an out-of-range drift
rejects the step without publishing fields, particles or clock.

## Fixed synchronized subcycles

Set `subcycles=4` to advance four coupled Boris–Yee fine intervals per
accepted macro step `dt`. The represented macro duration must divide
exactly into normal Float32 fine durations. The reported Maxwell CFL,
particle drift bound and native arithmetic checks apply at the fine
cadence. Each fine interval completes both particle kicks and uses its
own trajectory impulse to advance Maxwell. All populations share the
cadence. The owner publishes fields, particles, diagnostics and clock
only after every fine interval has passed its device checks.

The device sums the fine impulses in order for the macro checkpoint.
The diagnostics report exact source work summed over each fine interval
using its actual two electric endpoints. They also expose maximum fine
continuity and longitudinal Ampère residuals and the error from rounding
the macro impulse sum. The additional device workspace keeps two banks
of grid-sized fine fields and impulses, plus alternate position and
velocity buffers. Full histories transfer only for explicit snapshots,
diagnostics or persistence.

Raw and archive schemas 4, 5 and 6 bind the subcycled CIC, TSC and PCS
policies. Restore requires the same macro and fine intervals, validates
the impulse sum, and replays all latest fine Maxwell stages on the device.
Particles restore synchronized at the accepted macro endpoint. Metal
qualification includes fine-step equivalence, rollback on later fine
failures, and raw/archive continuation.

## Diagnostics and restart

`metal_yee_em_host_diagnostics(st)` evaluates exact host sums from the stored
fields, velocities and impulses. It reports `kinetic_energy`, `field_energy`,
`modified_field_energy` (the vacuum solver's modified energy),
`projected_gauss_error`, `last_charge_continuity_error`,
`last_longitudinal_ampere_error`, `last_source_work` (impulses against the
mean of old and new `E`), and the work residuals `last_field_work_residual`,
`last_modified_field_work_residual` and `last_particle_work_residual`. The
modified-field residual checks the exact discrete Yee work identity; the step
does not project energy. TSC and PCS diagnostics also carry the shape tag.
`metal_yee_em_host_snapshot(st)` copies the state to the host.

`save_checkpoint`/`load_checkpoint!` and `archive_run`/`load_archive!` use
integrator `:metal_yee_em_d1`, with single-step schemas 1, 2 and 3 for CIC, TSC and PCS. A restore needs
the same grid, `dt`, `c`, `background_charge`, `mean_electric_x`, `Bx`,
species order and factors, and shape; population sizes may differ. It
validates the fields and clock before publication. Both the seed and
the first completed step check the opening `Ex` against a Gauss solve
with the prescribed mean. For all three shapes the reader repeats the
latest Maxwell update from the saved opening fields and impulse,
including each fine interval when subcycling. The
[serial source checks](../benchmark/measurements/metal_yee_origin_2026_12_27/README.md)
cover the replay logic. These changes still require physical Metal
verification on Apple hardware.
`init!(st)` restarts the clock
and rebuilds `Ex` from the current particles, keeping the transverse fields.

`test/device/metal_yee_em.jl` compares three steps with a second program in
double precision, for each shape with undivided and divided steps. It also covers
charge continuity, the energy balance, raw and archive restart and refused steps.
The [device workflow](../.github/workflows/devices.yml) runs it on request
on a hosted Mac with a virtual Apple GPU. The speed and memory use on a physical
Apple GPU are not measured yet.
Relativistic motion, more spatial dimensions and material boundaries are not
supported.
