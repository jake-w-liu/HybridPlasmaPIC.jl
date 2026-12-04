# Raycon electron heating in the toroidal annulus

`raycon_annulus_heating` turns a completed [Raycon](RAY_TRACING.md#raycon-tokamak-mode-conversion)
absorption history into a fixed electron heating profile for
[ToroidalAnnulusHybridPIC](TOROIDAL_ANNULUS_HYBRID.md). Build the Raycon
problem and the hybrid mesh from the same `PlasmaUnits`; the annulus uses ion
inertial lengths and inverse ion gyrofrequency.

```julia
rays = Raycon.trace_rays(units, problem; s, theta, kr, kz, amplitude=true)
rf = raycon_annulus_heating(mesh, problem, rays;
    electron_species=1, electron_power=0.01)
simulation = ToroidalAnnulusHybridPIC(mesh, ions; beta0, pe0, rf_heating=rf)
init!(simulation, ions)
step!(simulation, ions, dt)
budget = toroidal_annulus_diagnostics(simulation, ions).rf_heating
```

The second method, `raycon_annulus_heating(mesh, units, problem;
electron_species, electron_power, s, theta, kr, kz, ...)`, runs the trace
with `amplitude=true` itself. Precomputed histories must use the normalized
(`d_i`) positions returned by the `PlasmaUnits` Raycon methods. Both methods
accept `power_envelope` (see below).

## Power transfer

- `electron_species` must select a negative-charge Raycon species.
- Each ray must end with status `:end_of_span` or `:left_domain`, in both the
  ray and the amplitude result, with finite samples. Anything else, including
  a decreasing absorption history or a nonpositive major radius on an
  absorbing segment, is rejected.
- Each positive increment of cumulative absorption between accepted samples is
  placed at the segment midpoint `(R, Z)`. The logical radius and angle use
  `R − R0` and `Z/kappa` for elongation `kappa`.
- Midpoints inside the annulus are deposited by radial and poloidal CIC
  weights (exact partition of unity). Midpoints outside count toward
  `outside_power`.
- All increments are scaled by `electron_power / (total recorded absorption)`.
  `electron_power` is the calibrated power in that channel, in normalized
  energy per unit time.
- Power is spread evenly over toroidal sectors and divided by the shaped
  cell volume.

The profile satisfies

```text
electron_power = annulus_power + outside_power
annulus_power  = sum(node_volume * deposited_power_density)
```

Limits: the source is fixed, one-way and axisymmetric. The hybrid step does
not retrace rays, and only the selected electron channel is used. There is no
wave momentum transfer and no plasma feedback on launch power or deposition.
The midpoint approximation depends on ray resolution, especially near the
radial walls.

## Evolution, work and restart

At every annular RK stage the pressure equation gains
`(gamma-1)*deposited_power_density` before the rate is rounded. The changed
pressure feeds the later-stage Ohm solve and the final field refresh. No
charge or particle momentum is injected.

`toroidal_annulus_diagnostics(...).rf_heating` reports `annulus_power`,
`outside_power`, `last_work`, `cumulative_work`, `cumulative_outside_energy`
and the stage defects with RF work removed (`last_stage_defect`,
`cumulative_stage_defect`). The base annular report keeps its raw stage
defect, which includes the source.

Checkpoints and archives store the fixed power profile and the exact elapsed
exposure `rf_elapsed`. RF heating adds one to the base annular schema; the
full schema list is in [TOROIDAL_ANNULUS_HYBRID.md](TOROIDAL_ANNULUS_HYBRID.md).
Restore requires the same mesh, profile and model. Only accepted steps add
work.

## Time-dependent launch power

`power_envelope=(times=..., gains=...)` sets a nonnegative piecewise-linear
gain `g(t)` of the simulation clock. Knots round to the mesh precision, must
be nonnegative and strictly increasing, and are then held as exact rationals.
The gain is zero outside the knots (closed at both ends). `electron_power` is
the power at `g = 1`, so the applied annulus power is `g(t)*annulus_power`.

```text
I(t) = ∫₀ᵗ g(s) ds              exact trapezoid prefix
G    = (I(t1) − I(t0)) / h       one gain for every RK stage of a step
```

Because RK weights sum to one, a step adds exactly
`annulus_power*(I(t1) − I(t0))` and cumulative work is
`annulus_power*I(time)`. The delivered energy is exact, but the coupling is
second order in time where the gain changes within a step (local error
`O(h³)` times the gain slope); fourth-order accuracy holds only where the gain
is constant. Both half-steps of a material step use the same `G`. Endpoint
observations use the instantaneous `g(time)`.

Extra diagnostics: `envelope` (the knots), `power_gain = g(time)`,
`cumulative_exposure = I(time)` and `last_exposure = I(time) − I(rf_opening)`.
`rf_opening` is the start of the last accepted interval (zero before the first
step). Restore checks only that `rf_opening + h` rounds to the saved clock, so
the `last_*` values trust the saved opening; cumulative values depend only on
the published time. Unit gain over an exactly represented clock reproduces
the unscheduled source bitwise, and zero gain reproduces unheated evolution.

A scheduled source binds its knots in the configuration and stores
`rf_opening`. Its schema is the unscheduled RF schema plus 56 (58 and above),
so it never collides with schemas 1–56.

Source: [`src/raycon/annulus_heating.jl`](../src/raycon/annulus_heating.jl),
[`src/electrons/annulus_rf_heating.jl`](../src/electrons/annulus_rf_heating.jl).
Tests: [`test/test_raycon_annulus_power_envelope.jl`](../test/test_raycon_annulus_power_envelope.jl).
