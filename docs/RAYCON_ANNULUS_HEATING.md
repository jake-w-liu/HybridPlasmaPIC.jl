# Raycon electron heating in the toroidal annulus

`raycon_annulus_heating` maps a completed Raycon absorption history to a
fixed electron heating profile for [ToroidalAnnulusHybridPIC](TOROIDAL_ANNULUS_HYBRID.md).
Use the same reference scales to build the Raycon problem and interpret the
hybrid mesh. The toroidal annulus uses ion inertial lengths and ion
gyrofrequency time units.

```julia
rays = Raycon.trace_rays(units, problem;
    s, theta, kr, kz, amplitude=true)
rf = raycon_annulus_heating(mesh, problem, rays;
    electron_species=1, electron_power=0.01)
simulation = ToroidalAnnulusHybridPIC(mesh, ions; beta0, pe0, rf_heating=rf)
init!(simulation, ions)
step!(simulation, ions, dt)
budget = toroidal_annulus_diagnostics(simulation, ions).rf_heating
```

Here `units` defines the normalized Raycon problem `problem`, `ions` is
the ordered population vector, and the remaining launch and initial values
come from the simulation setup. The shorter
`raycon_annulus_heating(mesh, units, problem; electron_species, electron_power, s, theta, kr, kz)`
traces with amplitude transport before constructing the source. The overload
for precomputed histories expects positions in the normalized `d_i` units
returned by the `PlasmaUnits` Raycon API.

## Power transfer

`electron_species` selects one negative-charge Raycon row. For each ray
branch the source uses nonnegative differences of cumulative absorption
between consecutive accepted samples. The ledger starts at zero for each
branch. Duplicate samples at a conversion carry no additional absorption.
A normal end or a ray leaving the plasma can provide a completed interval.
An incomplete or nonfinite trajectory, a decreasing absorption history or
a failed parent branch rejects source construction.

The WKB amplitude history determines the spatial distribution. Supply
`electron_power` as the total calibrated power in the selected channel, in
normalized total energy per unit time. Every increment receives the same
scale, given by that power divided by the selected channel's total recorded
absorption. An increment is evaluated at the poloidal midpoint of its
recorded trajectory segment. A midpoint inside the annulus deposits through
radial and poloidal CIC weights with exact represented partition of unity.
For vertical elongation `kappa`, the meridian uses `Z/kappa` when determining
the logical radius and angle. The source assigns equal power to each toroidal
sector and divides by the actual shaped SBP volume. Midpoints outside the admitted radial interval
contribute to `outside_power`. The source preserves

```text
electron_power = annulus_power + outside_power
annulus_power  = sum(node_volume * deposited_power_density)
```

The fixed source is one-way and axisymmetric. The hybrid evolution does
not retrace the rays or change the selected-channel power. Ray resolution
controls the midpoint approximation, especially near the radial surfaces.
Other Raycon species, wave momentum transfer, launch power that responds
to the plasma and self-consistent deposition feedback remain open.

## Evolution, work and restart

At every actual annular RK stage, the pressure equation adds
`(gamma-1)*deposited_power_density` before the complete rate rounds.
The changed pressures feed the later-stage Ohm solve and the final field
refresh. The source does not inject any charge or particle momentum.
The RF work uses the exact sum of the represented accepted durations.
The diagnostic separates this applied work and the power assigned outside
the annulus from the remaining represented spatial and RK defects. The
original annular report keeps its full stage-energy balance, including the
source in its raw stage defect. `budget.cumulative_stage_defect` subtracts
the RF work from that raw history.

Raw checkpoints and checksummed archives store the complete fixed power
profile and cumulative exposure. Circular meshes use schema 2 with RF
heating and schema 1 without it. Elongated meshes use schemas 4 and 3,
respectively. Restore requires the matching mesh, fixed profile and model
and checks the completed endpoint and exposure before publication. Only
accepted steps add source work.

## Time-dependent launch power

`power_envelope=(times=..., gains=...)` on either `raycon_annulus_heating`
method prescribes a nonnegative piecewise-linear gain `g(t)` of the
simulation clock. The knots round to the mesh precision, must be
nonnegative and strictly increasing, and then become exact rationals. The
gain is zero before the first and after the last knot, with closed ends.
`electron_power` stays the calibrated power at unit gain, so the applied
annulus power is `g(t)*annulus_power`. The exact exposure is

```text
I(t) = integral_0^t g(s) ds        (exact trapezoid prefix per segment)
```

A step from clock `t0` to the rounded clock `t1` of represented duration
`h` uses one exact mean gain `G = (I(t1) - I(t0))/h` at every RK stage. The
two source halves of a material step use the same `G`. The RK weights sum
to one, so the step adds exactly `annulus_power*(I(t1) - I(t0))` to the raw
stage defect, and the cumulative work telescopes to `annulus_power*I(time)`.
The delivered energy is exact, but the accuracy order is not. The pressure
rate depends on the pressure, and the stages see the mean `G` instead of
`g` at their own times. So the local error of a step is of order `h^3`
times the gain slope, and the source coupling is second order in time
wherever the gain varies within a step, with or without a knot inside it.
Fourth-order RK accuracy holds only over steps where the gain is constant.
Endpoint observations at initialization, after a step, before the next
operation and at restore use the instantaneous gain `g(time)`.

The state records `rf_opening`, the start `t0` of the last accepted RF
interval. It is zero before the first step and for unscheduled heat.
Validation requires `rf_opening + h` to round to the published clock, zero
at the first step and a positive value afterwards. More than one opening
can round to the same clock, and the checkpoint keeps no other record of
the previous clock, so restore checks the opening only to clock rounding.
A restored `last_exposure`, `last_work` and `last_stage_defect` trust the
saved opening. Cumulative values and continuation use only the published
time and do not depend on it. The diagnostics add
`power_gain = g(time)`, `cumulative_exposure = I(time)`, `last_exposure =
I(time) - I(rf_opening)` and the knots. Their `cumulative_work`,
`last_work`, `cumulative_outside_energy` and stage-defect splits use these
exposures. Unit gain over an exactly represented clock reproduces the
unscheduled source bitwise, and zero gain reproduces the unheated evolution.

A scheduled source binds its knots in the fixed configuration and stores
`rf_opening` in the checkpoint. Its schema is the unscheduled RF schema plus
56, so scheduled schemas start at 58 and never overlap schemas 1 through 56.
Unscheduled checkpoints keep their layout and schemas. The schedule is
prescribed and one-way; the plasma does not change the launch power.
Hosted acceptance of the scheduled source is pending.

Exact-revision runtime, spatial deposition refinement, absorption
calibration, equilibrium response, restart continuation and resource
qualification remain open.
