# Accounted magnetic antenna in a periodic hybrid simulation

`AntennaHybridStepper` advances kinetic ions and evolving scalar electron
pressure on a CPU Float32 or Float64 `FourierGrid`. It owns a detached copy
of a fixed spatial electric profile `E_ant`. Use the profile as a prescribed
Faraday drive or as a coupling mode for a finite energy reservoir.

```julia
using HybridPlasmaPIC

g = FourierGrid((16,), (2π,))
ions = ParticleSet{1,Float64}(32)
load_lattice!(ions, (0.0,), g.L, (32,))
set_density_weight!(ions, 1.0, g)
Ey = [0.01 * sin((j - 1) * g.dx[1]) for j in 1:g.n[1]]
profile = (zeros(length(Ey)), Ey, zeros(length(Ey)))
st = AntennaHybridStepper(g, HybridModel(EvolvingElectrons(5 / 3)), profile)
fill!(st.inner.fields.pe, 0.1)
init!(st, ions)
step!(st, ions, 0.001; NB = 2)
work = antenna_work(st)
```

The constructor accepts the usual NGP, CIC and TSC hybrid shapes.
Choose `HybridModel(TransportElectrons(5 / 3); η=0.02, ηH=0.001)` to use
Ohmic and hyperresistive transport. The canonical `ConductingElectrons`,
`FieldAlignedConductingElectrons`, `FluxLimitedConductingElectrons`,
`FieldAlignedFluxLimitedConductingElectrons`,
`FieldAlignedSpitzerConductingElectrons` and
`FaceFluxLimitedConductingElectrons` policies are also supported under their
own grid, density, pressure, magnetic direction and timestep requirements.
The face-flux policy supports periodic Cartesian grids in one, two or three dimensions.

Set
`envelope = (times = [0.0, 0.1, 0.2, 0.3], gains = [0.0, 1.0, -1.0, 0.0])`
for a signed piecewise-linear drive. The knots use absolute simulation time
from initialization. The stepper copies the inputs and requires finite gains
and strictly increasing nonnegative times after grid conversion. Gain is zero
outside the knot interval. `recommended_dt(st; NB)` uses the ordinary hybrid
magnetic, resistive and conductive subcycle guidance. The imposed source
can still make a field state inadmissible at that timestep.
A zero duration leaves fields, ion phase and ledgers as they were. A nonzero
duration that vanishes in grid precision is rejected. The profile and grid
configuration stay fixed for the life of the state. Use the inner fields to
seed the initial state, then advance through the outer integrator. The outer
integrator checks its source clock against the completed hybrid phase. If an
inner step breaks this match, reinitialize or restore the outer state.

## Source order and work

The canonical hybrid step advances particles, then advances the field and
pressure from the frozen midpoint ion moments. Resistive heating and
conductive heat transport occur in those existing pressure stages.
At this boundary the position,
magnetic field and pressure are at integer time and the stored ion velocities
are at the carried half level. The antenna changes only the magnetic field at
this boundary,

```text
B_after = B_before - integral * curl(E_ant).
```

For a constant drive, `integral = h`. With an envelope, it is the exact signed
area under the represented gain between the stored start and end times. A
prefix integral and binary knot search handle intervals crossing any number of
knots. The timed field update rounds only the final affine expression from the
represented B and curl. A zero net area leaves the field unchanged by the
source, including when gains cancel over the interval. A positive timed step
must advance the represented clock. The signed area is available as
`antenna_work(st).last_envelope_integral`.

The complete electric field and the separate carried ion force for transport
closures are rebuilt from the driven field by the canonical endpoint moment
and ion predictor recomputation. The antenna supplies magnetic work only.
`NB` partitions the ordinary
magnetic and pressure evolution. It does not repeat the antenna impulse.
This post-field source split is first order for noncommuting dynamics. The
standard spectral curl preserves discrete magnetic divergence up to rounding.

The recorded source work is the exact represented change of magnetic energy
across that one operation,

```text
W = (product(dx) / 2) * sum(|B_after|² - |B_before|²).
```

Both field reductions and their difference retain the stored operands exactly.
The direct magnetic work can be positive or negative even with a fixed profile.
`antenna_work(st).last` and `.total` report the latest and accumulated work.
`.reservoir_change = -total` is the change of the external drive's energy
account from initialization. In prescribed mode this is a signed work
account. The ledger measures this source operation independently of the
ordinary hybrid evolution's energy error.

The canonical evolving-pressure transaction restores all public fields, ion
phase, clock, carried force and any thermal receipt if the drive or subsequent
endpoint build fails. For an unequal field-aligned conductivity, a driven
field that loses its magnetic direction rejects inside this transaction. The work
receipt stays provisional until that full step completes. A failed step can
change private scratch. A zero profile selects the canonical source-free step
and maintains a zero work ledger.

## Finite reciprocal reservoir

Pass `reservoir=(energy=1//8, polarity=1)` to set the initial stored energy
and amplitude polarity. Energy accepts finite nonnegative integers, rationals
and IEEE Float16, Float32 or Float64 values. Polarity is `1` or `-1`. An
initially empty reservoir can absorb energy from a magnetic field with a
nonzero projection on the antenna mode.

Let `C=curl(E_ant)` be the cached represented mode. The brackets below
denote the magnetic inner product, weighted by the cell volume. With signed
coupling variable `s`, the isolated source equations and their midpoint
impulse are

```text
dB/ds = -a C,      da/ds = <C,B>,      a²/2 = reservoir energy
beta = <C,B_before>,   S = <C,C>
delta = s (a_before + s beta/2)/(1+s² S/4)
B_target = B_before - delta C
a_target = a_before + s (beta - delta S/2)
```

For each step, `s` is its duration with constant gain or the exact signed
envelope integral. In this mode `E_ant` sets the electric profile per unit
reservoir amplitude. The source starts with the stored polarity and the
square root of twice the remaining energy, rounded down in magnitude at
the grid's significand precision. It retains the new amplitude's sign and
keeps the previous sign if the target amplitude equals zero.
The isolated midpoint conserves magnetic energy plus `a²/2` before field
rounding. [Implicit midpoint and quadratic invariants](https://unige.ch/~hairer/poly_geoint/week2.pdf#page=5)

The source stages the nearest-rounded field. If its exact represented work
would spend more than the available energy, the same affine field is staged
with rounding toward zero. The resulting magnitude of each component is
bounded by its exact midpoint target, whose work is bounded by the
available energy at the start of the source interval. The actual field work
debits or credits the reservoir.
The hybrid pressure and field update before this source and the carried-force
refresh afterward retain their usual order. The entire step must succeed
for the reservoir phase and work to publish.

`antenna_work(st)` reports `reservoir_energy`, `reservoir_polarity` and
`last_magnetic_impulse`. The `last_rounding_work` is the represented
magnetic change minus the midpoint's exact work from its starting amplitude.
`bounded_rounding` indicates the use of rounding toward zero. A zero
envelope integral preserves the magnetic endpoint and reservoir polarity.
A zero curl yields an inactive source. Positive steps require an advancing
represented clock. The ordinary hybrid stability guidance applies to the
hybrid stages.

### Supply power to the finite reservoir

Set `reservoir_power=P` with a finite reservoir to supply a constant
nonnegative energy per unit source time. Before the midpoint source,
the reservoir receives exactly `P*(t_after-t_before)` on the represented
source clock. The midpoint then exchanges magnetic work from that
replenished energy, retaining the original signed coupling envelope and
polarity rule. The supply changes neither the field directly nor the
previously accepted ion phase. A zero-curl antenna may accumulate supply
while the field source stays inactive.

`last_reservoir_supply` and `cumulative_reservoir_supply` report the exact
external input. `reservoir_change` is cumulative supply minus cumulative
magnetic work. Adding the initial energy gives the available reservoir
energy. A failed step leaves the accepted source clock and supply intact.
Omitted or scalar zero power keeps the original diagnostics and restart formats.

For a time-dependent supply, use an exact piecewise-linear power schedule.

```julia
reservoir_power = (times = (0, 1 // 3, 2 // 3, 1), powers = (0, 3, 1, 0))
```

Supply at least two matching knots. Times are finite, nonnegative and
strictly increasing. Powers are finite and nonnegative. Integer, rational,
Float16, Float32 and Float64 knots are used exactly, including knots
between two adjacent grid-clock values. Power is zero before the
first knot and after the last. The source credits the difference of the
exact integrated power at the two accepted clock endpoints before the
midpoint. This includes every piece crossed by a step. The example supplies
a total of `4//3` energy units by time 1.

The power schedule and the signed RF gain envelope are independent.
Supply accrues on accepted steps even if the RF integral or curl is
zero. A zero-duration call leaves both ledgers unchanged. An explicit
all-zero schedule still uses the scheduled policy and requires a reservoir.

## Persistence

`save_checkpoint(path, st, ions)` and `archive_run(path, st, ions; rng_seed=...)`
store the canonical hybrid phase, exposed fields, floor history, spatial
profile, source clock and completed work receipt. Ideal evolving electrons use
schema 1 with `:post_field_magnetic_work`, or schema 2 with
`:post_field_envelope_work`. Transport closures use schema 3 with
`:post_transport_field_magnetic_work`, or schema 4 with
`:post_transport_field_envelope_work`. The transport payload includes the
canonical inner carried ion force, closure policy, and any retained conduction
receipt. Timed schemas also store the represented knots and the start of the
last source interval. Restore into another
`AntennaHybridStepper` with the same grid, profile and envelope policy
using `load_checkpoint!` or `load_archive!`. Ion input can be a single population
or an ordered collection. Ordinary vector storage can change size.

The finite reservoir uses schema 5 for ideal evolving electrons and schema 6
for transporting electrons. Both store the initial energy and polarity, the
represented curl, and the last accepted pre-source field and midpoint receipt
when active. A timed reservoir also stores its prescribed envelope. Restore
replays the last magnetic source operation in scratch storage, checks its
endpoint against the saved field, and restores the accepted phase and ledger.
Positive constant supply uses schemas 7 and 8 for the same closure
families. A power schedule uses schemas 9 and 10, retaining the original
exact knots separately from any RF envelope. Raw and archive restore bind
the power policy and rebuild the replenishment from the validated source
clock before replaying the midpoint. Scalar zero retains schemas 5 and 6.
The archive uses the checksummed container and records `rng_seed` as provenance.

Independent runtime checks of energy transfer, source refinement, late step
rollback and raw/archive continuation remain open for the finite reservoir.
Supply qualification should check a dormant zero-curl model, an initially
empty active reservoir, a step crossing several exact knots, zero exterior,
variable represented time increments, signed envelope work, a late failed
step, and raw and archive continuation with changed-power rejection.
Direct RF particle forcing, Raycon coupling, radiation, non-scalar closures
and device backends remain separate capabilities.
