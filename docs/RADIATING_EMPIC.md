# Radiation drag in periodic electromagnetic PIC

`RadiatingEMPICStepper` adds reduced radiation reaction to the actual
relativistic spectral EMPIC particle and field update. It supports periodic
1D3V, 2D3V and 3D3V CPU Float32 or Float64, nearest rounding, gradual
underflow and NGP, CIC or TSC. It uses a generic `EMPIC` collection with all
populations mobile, zero background charge, `neutrality=:require` and ordinary
particle vectors. A macro interval can use several field intervals, dividing
species strides, staggered persistent events, or a full-time projected
Euler–Heun controller. The wrapper owns the inner state and particles
exclusively while advancing them.

```julia
inner = EMPIC(grid, species; background_charge=0, neutrality=:require,
    relativistic=true, n_sub=1, c)
state = RadiatingEMPICStepper(inner, species;
    dt, radiation_coefficients=(K_e, K_i))
init!(state, species)
step!(state, species)
losses = radiation_ledger(state)
```

Supply one finite nonnegative coefficient per population in the units of
[`apply_radiation_reaction!`](../handoff/history/RADIATION_REACTION_PLAN.md). Each `K` multiplies
the invariant formed from the actual gathered `E + v × B` and `v ⋅ E`.
Any species-dependent charge and mass factors for the chosen normalization
belong in `K`. Neutral populations require `K = 0`.
Staggered policies use the canonical reduced frozen-rate drag with exponential
momentum decay.

## Time levels and current for staggered policies

Initialize with physical velocities, positions and seed fields at `t = 0`.
At an established step, gather `Eⁿ` and centered `Bⁿ` at `xⁿ`. The Lorentz
kick advances from the preceding to the outgoing half-level. At that same
position, use its outgoing velocity and gathered fields to evaluate the drag
invariant and apply drag over the interval between the two carried velocity
centres. This is a Lorentz-then-drag split with a frozen rate.

The first field step backs up the Lorentz velocity and magnetic field before
the kick. In the synchronous policy the first drag covers half a field
interval. Later kicks cover a full interval when that interval stays fixed,
or the average of the previous and current adjacent intervals. For a dividing species,
let `Hnew` be its new kick interval and `Hold` its previous interval.
The first drag covers `Hnew/2`. After startup a due kick bridges the two
represented velocity centres and applies the drag over
`Hold/2 + Hnew/2`. A species drifts on every field interval using its
carried velocity, and receives no additional drag between its kicks.
The exact per-kick losses combine into the latest macro receipt.

Use `set_empic_schedule!(state; species_stride)` to replace future
dividing strides. The field substep count and last accepted species
intervals stay fixed at that boundary. The source clock records completed
macro boundaries, and the nested EMPIC diagnostics give each species'
carried velocity offset.

With a persistent event schedule, each species receives its first half
interval of drag at bootstrap. Later drag runs only when its kick is due,
using the same represented duration between carried velocity centres
used by the Lorentz kick. The cooled velocity drives all actual drifts
until the next kick. A macro interval with no due active kick adds zero
to the ledger. A carried velocity centre can lie ahead of the public
field boundary, so the radiation receipt follows the carried phase.
Use the persistent proposal keywords of `set_empic_schedule!` on the
wrapper to change future selections. The pending kick deadlines stay fixed.

Pass `variable_dt=true` at construction and call `step!(state, species, h)`
to supply the next macro interval. The constructor's `dt` remains the default
argument. In the unscheduled and dividing modes the actual field interval is
the represented `h/n_sub`. The prior accepted field and species intervals still
set the incoming half-levels. Persistent events carry the absolute kick
deadlines, including deadlines that lie on or beyond the new macro boundary.
The new macro interval chooses the end of the current call.

The cooled velocity drives the actual wrapped displacement during the
interval, the recorded midpoint current and endpoint charge. The canonical
continuity correction and Maxwell update then use those particle sources.
The drag does not change charge, marker weight or provenance. With every
`K = 0`, the wrapper delegates to the bare canonical EMPIC candidate and the
ledger stays zero. A zero timestep validates the ready state without moving
or accounting anything.

## Full-time projected Euler–Heun

Construct the inner `EMPIC` with a persistent nominal calendar and a closed
`error_control` configuration. The full-time controller admits CIC or TSC.

```julia
inner = EMPIC(grid, species; background_charge=0, neutrality=:require,
    relativistic=true, c, species_dt, event_budget, error_control)
state = RadiatingEMPICStepper(inner, species;
    dt, radiation_coefficients=(K_e, K_i), variable_dt=true)
init!(state, species)
step!(state, species, dt)
```

Let `r = 1 - |v|²/c²`. The reduced radial momentum derivative per unit
particle mass is `-K χ² v/r`. The radial derivative of `p = v/sqrt(r)`
gives the velocity derivative `-K χ² sqrt(r) v`. Both force evaluations
add this term to the exact Lorentz increment before rounding the complete
velocity. They use the gathered fields and represented velocity from the
origin and projected Euler states, respectively. The drag participates in
the Euler/Heun position, velocity and field comparison that accepts or halves
an interval. The controller deposits actual stage velocities, including
the Euler velocity with drag, and projects the currents against represented
branches. Both particle velocity and magnetic field are synchronized.

For each stage of represented duration `h`, the external momentum receipt
per marker is `h * m*w * K χ² * v/r`. The energy receipt contracts the same
momentum derivative with that stage's velocity, giving
`h * m*w * K χ² * |v|²/r`. The accepted Heun receipt averages the two
stage contributions and sums over markers and accepted intervals. These
are exact rational receipts of the quadrature. They are separate from
electric particle work and from the measured kinetic energy change.
The field, particle and coupling defects sum to represented total energy
change plus the radiation sink. Rejected trials add no sink and retain
their replayable reason, location and work counters. `radiation_ledger`
returns signed momentum and nonnegative energy for the latest macro
interval and all accepted intervals.

`set_empic_schedule!(state; error_control=...)` changes future controller
proposals. The historical controller, actual represented inner durations,
and configured radiation coefficients determine replay. The exact source
clock follows the controller's requested interval boundaries. The
controller separately reports represented elapsed time and the public time
built from its actual accepted intervals.

## Mechanical accounting for staggered drag

For each marker let `v₀` and `v₁` be the represented velocities immediately
before and after the drag operation, with `sᵢ = |vᵢ|²` and
`rᵢ = sqrt(1 - sᵢ/c²)`. Using the original marker weight and physical mass,
the signed sink receipt is

```text
ΔK = (m*w) * (s₀ - s₁) / (r₀*r₁*(r₀ + r₁))
ΔP = (m*w) * (v₀ - v₁)/r₀ + v₁*ΔK/c²
```

These are the local kinetic energy and momentum losses from the drag.
The formulas eliminate subtraction of separately rounded Lorentz energies.
The ledger resolves exact velocity differences and relativistic gaps from
the stored IEEE operands, rounds the roots and per-marker receipt at a
private 256-bit precision, and sums the resulting dyadic receipts exactly.
Its `last` and `total` records each contain `energy` and signed 3V `momentum`.
The electromagnetic diagnostics also report the ledger and source clock.
The mechanical sink measures the represented drag map separately from the
Lorentz kick and field update. It supplies no radiation spectrum, photon
transport, electromagnetic recoil field or conservation certificate for an
entire field–particle step.

## Failure and restart

The stage holds the predicted positions, velocities, charge/current and
Maxwell fields in the canonical private EMPIC candidate. The source receipt,
clock and physical state publish together after the complete interval has
passed. A rejected source or field operation preserves the prior public
state and ledger. Reuse restarts from the public boundary. Source evaluation
is deterministic and contained within the field and particle transaction.

`save_checkpoint` and `archive_run` store the canonical relativistic
collection checkpoint, fixed source coefficients, constructor interval,
completed source clock and ledger. The fixed unscheduled one-interval policy
retains schema 1.
Subcycled or dividing policies use schema 2, which checks the fixed macro
and fast durations, the original nested schedule and the count of actual
field intervals represented by the saved clock.
Fixed persistent radiation uses schema 3 and carries the nested exact event
calendar, represented field time, pending kicks and mechanical ledger.
The exact time must equal the accepted macro count times its original
macro duration. The latest ledger receipt is zero when the saved event
report contains no kick with a positive radiation coefficient.
Restore requires the same configuration and ordered population counts and
q/m. The field clock must match the fixed sequence of represented timesteps.
Restore preserves the saved staggered fields and current along with the ledger and prepares future candidates from that state. The serialized ledger
is completed history. The prior source inputs cannot be reconstructed from
the saved endpoint alone. Pass `rng_seed` to the archive API for provenance.

The implementation has been source-reviewed. Numerical and restart behavior
still require independent acceptance, including zero-source equivalence,
field-coupled cooling and current, changes in dividing strides, rollback,
and interval refinement. Persistent tests also need due kicks on both
sides of a macro boundary, a macro interval without kicks and continuation
with pending deadlines.

Variable unscheduled/dividing radiation uses schema 4. The source stores the
prior public clock and both exact endpoints of the latest accepted interval.
Restore replays the `n_sub` represented additions from the saved public clock
and checks their exact elapsed duration separately. Variable persistent
radiation uses schema 5. It matches both exact endpoints and the prior public
clock to the nested event report. Both policies expose these clocks as
`source_phase` in the electromagnetic diagnostics. Previous accepted steps
contribute to the retained exact clock, with the latest macro phase available
for replay. Fixed and variable restores require the matching constructor policy.
Variable-interval radiation also needs independent source-current refinement
and restart cases with mixed intervals.

Full-time radiation uses schema 6 for fixed or variable macro intervals.
It binds the source mode and coefficients to the wrapped full-time phase.
Restore replays accepted field and particle stages and their work receipts,
and rechecks rejected trials with the same radiation force. The saved
radiation ledger, accepted error controller, and full-time particle and
field sources must agree before publication. Ordinary full-time EMPIC
checkpoints and staggered radiation schemas 1–5 retain their layouts.
Runtime qualification includes zero-source equivalence, radiation-current
coupling, signed momentum and energy quadrature, halving and late rollback,
and fixed and variable restart with pending nominal deadlines.
