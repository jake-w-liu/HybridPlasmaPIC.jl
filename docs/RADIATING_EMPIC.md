# Radiation drag in periodic electromagnetic PIC

`RadiatingEMPICStepper` adds reduced radiation reaction to the relativistic
spectral EMPIC particle and field update. The drag acts on the same velocities
that drive the current, so radiative cooling feeds back on the fields.

Requirements, checked at construction:

- periodic 1D3V, 2D3V or 3D3V on the CPU, Float32 or Float64, with nearest
  rounding and gradual underflow;
- a generic `EMPIC` collection with `relativistic=true` and
  `neutrality=:require`; a fixed uniform background can supply part of the
  charge balance;
- ordinary `Vector` particle storage;
- NGP, CIC, TSC or PCS shapes (the full-time controller excludes NGP),
- an inner state that has not been stepped yet.

```julia
inner = EMPIC(grid, species; background_charge=0, neutrality=:require,
    relativistic=true, n_sub=1, c)
state = RadiatingEMPICStepper(inner, species;
    dt, radiation_coefficients=(K_e, K_i))   # variable_dt=false by default
init!(state, species)
step!(state, species)
losses = radiation_ledger(state)
```

Supply one finite nonnegative coefficient `K` per population, in the units of
`apply_radiation_reaction!` (docstring in
[`src/particles/radiation_reaction.jl`](../src/particles/radiation_reaction.jl)):

```text
w = E + v×B,   χ² = |w|² − (v·E/c)²,   F_rad = −K γ² χ² v
```

`E` and `B` are the fields gathered at the particle. Put any species-dependent
charge and mass factors for your normalization into `K`. Neutral and fixed
populations must use `K = 0`. Fixed populations (`mobile[i] = false`) deposit
charge only and require zero stored velocity. Positive coefficients must
survive conversion to the particle precision. Empty populations retain
their kick schedule but cannot contribute radiation work. Persistent
calendars and the full-time solver fix the marker weights between
initializations. Both check that nonzero work has a positive-weight
emitter, even when a change to the saved particle defect balances the
full-time energy.
See the [receiver history checks](../benchmark/measurements/radiation_receiver_2026_12_29/refills/README.md).
With every `K = 0` the wrapper
reproduces the bare EMPIC step and the ledger stays zero. A zero timestep only
validates the state.

The wrapper owns the inner state and the particles while it advances them.
Particle, field, source clock and ledger values publish together after the
whole interval succeeds. A rejected source or field operation leaves the
previous public state and ledger unchanged.

## Time levels and current for staggered policies

The staggered policies (synchronous, dividing species strides, persistent
event schedules) use the frozen-rate drag with exponential momentum decay,
applied as a Lorentz-then-drag split:

1. Initialize with velocities, positions and seed fields at `t = 0`.
2. At a kick, gather `Eⁿ` and centred `Bⁿ` at `xⁿ` and apply the Lorentz kick.
3. At the same position, evaluate `χ²` from the outgoing velocity and the
   gathered fields, and apply drag over the interval between the two carried
   velocity centres.
4. The cooled velocity drives the wrapped drift, the midpoint current and the
   endpoint charge. The continuity correction and Maxwell update use those
   sources.

The drag never changes charge, marker weight or particle provenance.

Drag durations:

| Situation | Drag interval |
| --- | --- |
| First kick (synchronous or dividing) | `Hnew/2` |
| Later kick, fixed interval | one full interval |
| Later kick, interval changed | `Hold/2 + Hnew/2` |
| Persistent schedule, bootstrap | first half interval of each species |
| Persistent schedule, later | only when that species' kick is due, over the same duration as its Lorentz kick |

`Hold` and `Hnew` are the previous and new kick intervals of a species. A
species drifts every field interval with its carried velocity and gets no
extra drag between kicks. A macro interval with no due kick adds zero to the
ledger. Because a carried velocity centre can lie ahead of the public field
boundary, the radiation receipt follows the carried phase.

Schedule control:

- `set_empic_schedule!(state; species_stride)` replaces future dividing
  strides. The field substep count and last accepted species intervals stay
  fixed at that boundary. The previous kick count must still divide
  `n_sub`. With three field intervals, the previous species interval can
  equal the entire macro interval or one third of it. A saved half interval
  would shift the next kick and is rejected even after a proposal change.
- The persistent proposal keywords of `set_empic_schedule!` change future
  event selections. Pending kick deadlines stay fixed.
- `variable_dt=true` at construction enables `step!(state, species, h)`, which
  sets the next macro interval (`dt` stays the default). In unscheduled and
  dividing modes the field interval is `h/n_sub`; the prior accepted intervals
  still set the incoming half-levels. Persistent events keep their absolute
  deadlines, including ones on or beyond the new macro boundary.

## Full-time projected Euler–Heun

Build the inner `EMPIC` with a persistent nominal calendar and a closed
`error_control` configuration (CIC, TSC or PCS):

```julia
inner = EMPIC(grid, species; background_charge=0, neutrality=:require,
    relativistic=true, c, species_dt, event_budget, error_control)
state = RadiatingEMPICStepper(inner, species;
    dt, radiation_coefficients=(K_e, K_i), variable_dt=true)
init!(state, species)
step!(state, species, dt)
```

For a fixed second population, set `mobile=[true, false]`,
`species_dt=[dt, zero(dt)]`, leave adaptation off for the fixed row and use
`radiation_coefficients=(K_e, zero(K_e))`. The charge participates in both
stage projections. Neither force evaluation includes a fixed row in the
radiation work.

Let `r = 1 − |v|²/c²`. The reduced momentum derivative per unit mass is
`−K χ² v/r`; for `p = v/sqrt(r)` this is the velocity derivative
`−K χ² sqrt(r) v`. Both force evaluations (origin and projected Euler state)
add this term to the exact Lorentz increment before the velocity is rounded.
The drag therefore takes part in the Euler/Heun comparison that accepts or
halves an interval, and in the deposited stage currents.

For a stage of represented duration `h`, the receipts per marker are

```text
momentum  h · m·w · K χ² · v/r
energy    h · m·w · K χ² · |v|²/r
```

The accepted Heun receipt averages the two stages and sums over markers and
accepted intervals. These exact rational receipts are separate from electric
particle work and from the measured kinetic-energy change. Field, particle and
coupling defects sum to the represented total-energy change plus the radiation
sink. Rejected trials add no sink and keep their replayable reason, location
and work counters.

`set_empic_schedule!(state; error_control=...)` changes future controller
proposals only. The source clock follows the controller's requested interval
boundaries.

## Mechanical accounting for staggered drag

For each marker, let `v₀` and `v₁` be the velocities just before and after
drag, `sᵢ = |vᵢ|²` and `rᵢ = sqrt(1 − sᵢ/c²)`. With the marker weight `w` and
physical mass `m`:

```text
ΔK = (m*w) * (s₀ - s₁) / (r₀*r₁*(r₀ + r₁))
ΔP = (m*w) * (v₀ - v₁)/r₀ + v₁*ΔK/c²
```

This avoids subtracting separately rounded Lorentz energies. The ledger uses
exact velocity differences from the stored values, rounds the roots and each
per-marker receipt at 256-bit precision, and sums the resulting dyadic values
exactly.

`radiation_ledger(state)` returns `(last, total)`, each with a nonnegative
`energy` and a signed 3-vector `momentum`. `electromagnetic_diagnostics` adds
`radiation`, `source_clock` and, for variable intervals, `source_phase`.

The sink measures the drag map only. It provides no radiation spectrum, photon
transport, electromagnetic recoil field, or conservation certificate for a
whole field–particle step.

## Passive receiver

Set `radiation_receiver=(capacity=Umax, fraction=η, cooling_power=P)` at
construction. All three quantities are finite and nonnegative, with
`0 ≤ η ≤ 1`. The defaults are `η=1` and `P=0`. Omit the receiver to keep
the original mechanical ledger. The receiver starts empty.

The receiver accounts for the drag transfer at macro boundaries. It has
a stationary mount and a thermal outlet with zero net momentum. It has
no field or particle feedback. For a completed interval with mechanical
loss `(E,p)` and opening storage `U`, the update is

```text
R = min(U, P Δt)
A = min(η E, Umax − (U − R))
U′ = U − R + A
```

The mount receives `(A/E)p` when `E>0` and zero otherwise. The remaining
energy and momentum escape. The fixed and dividing leapfrog schedules use
the exact sum of represented fast intervals for `Δt`. Persistent and
full-time schedules use the represented macro duration. Cooling can
continue during an interval with no drag. A zero-duration call changes
nothing. Rejected stages never credit or cool the receiver.

`radiation_ledger(state).receiver` includes the configuration,
`stored_energy`, and `last` and `total` accounts for `absorbed`, `escaped`
and `released`. Stored energy plus cumulative release and escape equals
the cumulative drag loss. This is a partition of that loss, so include
it only once in a combined energy balance.

The receiver keeps cumulative momentum as an exact rational. If cooling
repeatedly frees just enough capacity to accept part of each transfer,
successive factors `A/E` can introduce new denominator factors. The stored
receipt, checkpoint size and cost of later steps can then grow with the
number of accepted steps, even at fixed mesh and particle count.
The public reports reuse the latest verified increment. In a
[4,096-step cooled run](../benchmark/measurements/radiation_receiver_2026_12_29/tracers/totals/increments/README.md),
this saved 6,897,344 allocated bytes per ledger query. The exact
receiver history itself still occupied 1,011,120 bytes.

```julia
sample = radiation_ledger(state) do snapshot
    (; step = snapshot.source_clock[2], heat = snapshot.radiation.receiver.stored_energy)
end
```

The observer runs on request, after the lock is released. It receives a
detached snapshot of the completed step. Exceptions propagate. The solver
does not invoke the observer during a trial, roll back an accepted step
on observer failure or retry external writes.

## Failure and restart

`save_checkpoint` and `archive_run` store the relativistic collection
checkpoint, the coefficients, the constructor interval, the completed source
clock and the ledger. Pass `rng_seed` to `archive_run` for provenance.

| Schema | Source policy | Used for |
| --- | --- | --- |
| 1 | `:post_lorentz_pre_drift` | fixed `dt`, `n_sub = 1`, no schedule |
| 2 | `:post_due_lorentz_pre_drift` | fixed `dt`, subcycled or dividing strides |
| 3 | `:post_persistent_kick_pre_drift` | fixed `dt`, persistent events |
| 4 | `:variable_post_due_lorentz_pre_drift` | `variable_dt`, unscheduled or dividing |
| 5 | `:variable_post_persistent_kick_pre_drift` | `variable_dt`, persistent events |
| 6 | `:full_time_projected_euler_heun_radiation` | full-time controller, fixed or variable |

The optional receiver adds six to the schema number. It stores the
configuration and the opening and closing cumulative absorption and
release. Restore checks capacity, the available incident loss and the
latest exact cooling and absorption update. On step two the opening
totals describe a single transfer. Its absorbed energy fixes the share
of momentum even when the receiver filled. The same check applies later
if cooling power is positive and nothing has been released. Any deposit
before the most recent interval would already have cooled.
With positive cooling, if the earlier demand exceeded capacity and
the cumulative collection equals exactly one full receiver, only
one interval could have collected energy. A previous deposit would
have cooled before saturation and a later deposit would have found
space. Any partial release then measures a whole number of fixed
steps or a sum of admissible variable durations. The exact sums through
that deposit and after it must together fit the number of completed
intervals. The receiver bounds the number required by counting groups
of significant bits in each sum.

For staggered kicks, each earlier absorbed energy and release has a
denominator whose odd part divides the least common multiple of the
capacity, fraction and power denominators. The incident energy and
elapsed interval are dyadic and each update selects between two such
balances. [This constraint](../benchmark/measurements/radiation_receiver_2026_12_29/tracers/totals/README.md)
does not apply to the momentum share or full-time stage quadrature.

Each earlier release is bounded by one full receiver and the integrated
cooling power. The first interval begins empty, so it contributes no
release. If collection was limited by capacity and the receiver is now
below capacity, at least one interval began with a full receiver. At a
fixed step this requires cumulative release of at least `min(Umax, P Δt)`.
After exactly two earlier intervals, a loss to capacity followed by
partial depletion means the first interval filled the receiver. If the
release R was smaller than capacity, the second duration was R/P. Both
durations must fit the saved timing policy, including fast substeps
and their rounded clock in the dividing and synchronous schemes.

The persistent schedule also records the last kick time of each species
at the opening of the latest step. For a fixed macro duration, every
whole interval after the last kick with a positive drag coefficient
on a population with positive marker weight could only cool the receiver.
A kick of zero-weight tracers cannot supply a transfer or delay the start
of those cooling intervals. Restore checks the saved particles, which
can have different weights from the destination. Only cooling
through that last kick interval can have freed space for another deposit.
If capacity limited collection and the inventory is below what a full
receiver would retain after those dry intervals, saturation must have
occurred earlier. With d dry intervals this requires at least
`min(Umax, (d+1) P Δt)` of cumulative cooling.
When all earlier kicks with positive drag
coefficients fell in the first macro interval, the opening absorption
and momentum must match one deposit. This also holds for variable
intervals if all those kicks occurred at time zero or the two earlier
durations identify a first boundary after the last kick. If the inventory
survived and P is positive, R/P then gives the total duration after
that first interval. These checks cannot reconstruct every transfer.

Restore checks the following conditions.

- The same configuration, including the fixed background charge, ordered
  population counts, `q/m`, mobility and fixed or variable constructor
  policy. The nested collection checkpoint carries mobility and background
  charge in all six radiation schemas;
- schemas 1–2: the field clock must replay the sequence of represented fast
  intervals before observation, stepping, saving or restoring. Schema 3
  checks the exact macro count, nested event calendar and pending kicks.
- schemas 4–5: the saved `source_phase` (prior public clock and both exact
  endpoints of the latest interval) replays against the field clock or the
  nested event report. For schema 4 the first repeated fast interval must
  come from a representable macro duration divided by `n_sub`. Without
  subcycling, the sum of two earlier durations must round to the opening
  clock in a single addition. At later boundaries the exact prior sum
  must lie on the fast-step lattice and agree with the public clock within
  the accumulated half-ulp rounding bound;
- schema 6: accepted field and particle stages and their work receipts are
  replayed, rejected trials are rechecked with the same radiation force, and
  the ledger, controller and sources must agree before publication.

The saved ledger is completed history; earlier source inputs cannot be rebuilt
from the endpoint.

See [the stepper](../src/integrators/radiating_empic.jl),
[the receiver](../src/integrators/empic_radiation_receiver.jl) and
[`src/io/radiating_empic_checkpoint.jl`](../src/io/radiating_empic_checkpoint.jl).
`test/models/radiating_empic.jl` checks the drag law and the receiver's storage,
cooling and saturation. `test/models/radiating_empic_restart.jl` checks each
checkpoint schema, its replay and the rejected input. The frozen-rate factor's
error bound is in [RADIATION_FORCE_SPAN_PLAN.md](RADIATION_FORCE_SPAN_PLAN.md).

## Uniform beam reference and restart costs

[`benchmark/radiation_receiver.jl`](../benchmark/radiation_receiver.jl)
compares the electric field and four electron markers with a homogeneous
beam. Four fixed ions balance the charge. In the plane perpendicular to
the uniform magnetic field, the reference integrates proper momentum
`u = γv` and electric field using fourth-order Runge–Kutta. With unit
electron mass, negative unit charge and total marker weight one, it uses
`du/dt = −(E + v×B) − K γ² χ² v` and `dE/dt = n v`. It integrates the
recoil and infers energy loss from the kinetic and field energy changes.
The two reference resolutions must agree within `1e-12`.

The field reaches time `1/4` in 8, 16 and 32 steps. Carried velocities
and their receipts are compared half a step earlier. The largest absolute
error in velocity, field, radiated energy or recoil must show first order
for the split and second order for full-time Heun, each within 0.2 on both
doublings. Reversing the drag, omitting `γ²` or freezing the field must
change the reference velocity or field by over ten times the finest error.

The same script measures setup, five steps, diagnostics and both restart
formats on the six receiver schemas. A fresh process compares the saved
values, diagnostics and next step exactly. Baseline checkouts share the
same dependencies. Peak memory includes compilation and earlier cases.
These small deterministic cases test time accuracy and replay. They give
no spatial refinement or production scaling estimate.

At `e40c18af` the [receiver run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51891868208/job/160434941541)
measured orders 0.944 and 0.973 for the carried beam and 2.003 and
2.001 for the full-time beam. With 32 steps the largest errors were
3.61 × 10⁻⁴ in carried recoil and 9.14 × 10⁻⁶ in full-time radiated
energy. All six schemas (7–12) reproduced the diagnostics and next
step after both raw and archive restore.
