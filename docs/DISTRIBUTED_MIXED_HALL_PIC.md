# Live ions on mixed Hall pencils

`distributed_mixed_hall_pic` advances a D2/3 hybrid PIC state on CPU
pencils. Each rank stores complete SBP x lines, a transverse tile, and
the ions owned by that tile. The two x faces absorb outgoing ions and
can inject independent Maxwellian fluxes.
Transverse trajectories wrap periodically and can cross any number of
pencil boundaries. The solver uses the same projected Hall RK4 field
advance and boundary laws as the
[fixed-ion-moment operators](DISTRIBUTED_MIXED_HALL_OPERATORS.md).

## Construct and advance

Load MPI, PencilArrays and PencilFFTs, then call each operation on every
rank of the same communicator in the same order. Pass disjoint local
ion seed records in identical species order on all ranks. A species can
be empty on an individual rank. Each population uses ordinary CPU arrays,
the operator's Float32 or Float64 precision and three Cartesian velocity
components. Seed weights and charges must give finite deposited density
at least `physics.nfloor` at every node.

```julia
using HybridPlasmaPIC, MPI, PencilArrays, PencilFFTs

op = distributed_mixed_shock_operators((9, 8), (1.0, 1.0))
B = ntuple(_ -> distributed_field(op), 3)
fill!(parent(B[3]), 0.25)
physics = HybridModel(IsothermalElectrons(0.1); nfloor = 1e-6)
sim = distributed_mixed_hall_pic(op, physics, local_ions, B; shape=TSC())
step!(sim, 1e-4)
state = mixed_hall_pic_state(sim)
```

The constructor detaches the seed particles, routes them to their owners,
projects the initial magnetic field, and recovers the ion moments and the
Ohm fields. Use `shape=CIC()` (default) or `shape=TSC()` consistently
on every rank. The shape governs each field gather and ion moment deposit.
Both shapes retain lower-cell ownership, fold the stencil onto the two
physical x endpoints, and wrap across the transverse seams.
Use `EvolvingElectrons` with an independent positive `pressure`
pencil and a pair of `electron_inflow_pressure` values to evolve electron
pressure. The magnetic `targets` and `sat_speeds`, interior
`electron_conductivity`, and boundary `electron_thermal_bath` use the
fixed-moment API. Each simulation exclusively owns its own operator scratch.

### Affine electron heat flux

For an evolved-pressure face, set
`electron_thermal_bath=((outward_flux=(intercept=q0, slope=q1),), nothing)`
to prescribe outward flux on the low x face and insulate the high x face.
Each transverse owner contributes one represented face-cell area per
x-line. The global integral uses the corresponding full face area.
Each face can independently use insulation, constant flux, an affine flux
or a Robin bath with fixed or relaxing temperature. A zero slope selects
the corresponding constant flux.

The accepted represented step length `h` advances an exact physical
source clock. On an interval opening at `t`, the four RK4 pressure
stages sample `q0+q1*s` at `s=t, t+h/2, t+h/2, t+h`. The global
signed ideal heat is the analytic affine integral over that interval.
`report.field.thermal.boundary_heat` keeps the positive outward and
inward RK4 stage sums apart from net, represented work and rounding,
including when the profile crosses zero in the interval.

`mixed_hall_pic_state(sim).heat_phase` retains exact elapsed source time
and cumulative boundary heat for this mode. The public `time` keeps its
existing sequential rounding. If ion injection is active, the heat and
reservoir source clocks agree exactly. Variable step lengths are allowed.
A failed field, heat, or particle candidate leaves the accepted source
clock, cumulative heat, particles and fields unchanged.

The [relaxing Robin temperature](OPEN_HALL_THERMAL_BATH.md#relaxing-robin-temperature)
uses the same stage clock in its heat and entropy rates. The caller of the
fixed-moment pressure advance supplies `source_time` for either timed law
and owns that clock across calls.

## State, phase and exit work

The complete update uses the serial model's synchronous, first-order
field–particle ordering. Projected RK4 first advances the magnetic field
and any evolved pressure with the accepted ion moments held fixed. The
solver then computes the Ohm field at the new field phase with those
moments and gathers that electric field and magnetic field to the
starting ion centers. The original-factor Boris kick precedes the
full-step ballistic drift. An outward center reaching either x face at
or before the endpoint exits immediately after the kick. Surviving ions
move to their new pencil owners. They determine the new moments and
the stored completed-time Ohm field.

`mixed_hall_pic_state(sim)` returns the accepted clock, owned particle
records, fields and last global receipt. Treat the returned storage as
read-only. The receipt exposes separate exact mass, charge, momentum,
count and kinetic energy for each species and face, in low/high order.
It verifies the represented inventory after migration and absorbing
exits. Separate fields report the kick kinetic change, electric work
and their difference. The projected field and thermal reports cover
the same real step. A failed projection, rate, pressure or endpoint
density check leaves the complete published state unchanged.

## Field controller

By default each step accepts one projected RK4 field and pressure advance
of length `h`. Pass an integer `max_levels` to use the serial
`OpenHallHybrid` dyadic step-doubling controller instead:

```julia
sim = distributed_mixed_hall_pic(op, physics, local_ions, B;
                                 max_levels = 3, field_rtol = 1e-8, field_atol = 0)
```

Level `L = 0, 1, …, max_levels` splits the step into `2^L` segments of
length `δ = h/2^L`. Each segment advances one RK4 step of `δ` (coarse) and
two of `δ/2` (fine) from the same base with the accepted ion moments held
fixed. With exact global maxima over all owned nodes it accepts the fine
result when

    max |B_coarse − B_fine| ≤ field_atol + field_rtol · max(max|B_base|, max|B_fine|)

and, for evolved pressure,
`max |p_coarse − p_fine| ≤ pressure_atol + pressure_rtol · max(p_base, p_fine)`.
The fine result becomes the next segment base. A failed segment restarts
the step from the accepted field at the next level. A level whose `δ`
breaks the explicit conduction or Robin heat bound on any rank is skipped.
Unset tolerances default to `field_rtol = sqrt(eps(T))`, `field_atol = 0`,
`pressure_rtol = sqrt(eps(T))` and `pressure_atol = 0`. The pressure
tolerances are rejected for isothermal electrons. The field tolerances must
satisfy `field_rtol < 1` and define a positive gate, and
`max_levels < 8*sizeof(Int) - 2`.

Every accept or reject decision uses identical reduced values on all
ranks. If no level passes, every rank throws
`OpenHallControllerError(max_levels, :trial_limit, detail)`. An invalid
dyadic duration throws `OpenHallControllerError(level, :duration, err)`.
Unlike serial, an exception inside one RK4 trial (projection
nonconvergence, a nonfinite stage) is not retried at the next level: it
reaches the originating rank as `ArgumentError` and the other ranks as
`ErrorException`, so it rejects the whole step. In each case the
published state stays unchanged.

`report.field` sums the exact magnetic, face, thermal, conduction and
boundary heat receipts of the `2^(L+1)` accepted fine RK4 calls. Endpoint
energies come from the first and last call, so all ledger identities hold
for the whole step. An affine heat face reports its directional stage
quadrature over those `2^(L+1)` equal intervals. `report.field.controller`
holds `level`, `segments = 2^L` and the exact worst-segment `error`,
`tolerance`, `pressure_error` and `pressure_tolerance` (pressure values
are zero for isothermal electrons). Each segment costs three field
advances.

## Ion injection

Pass `sources` in species order with a `(low, high)` pair for each
population. Each member is an `OpenHallReservoir`
record. Zero density disables injection at that face. Set
`reservoir_seed` and the global `max_births`, `max_particles` and
`max_draws` limits explicitly. Positive ion populations must carry
globally unique encoded IDs. The default namespaces follow species order
starting at zero. Use `namespaces` to bind a different set of unique
namespace values.

Births are reserved from exact integrated face flux before the field
advance. A newborn drifts over its sampled fraction of the interval and
receives its first field kick on a later step. The report includes
`born`, `ion_energy_injected` and the global `reservoir_draws` count.
A birth that reaches a face before the endpoint also contributes to
`exits`. The final state retains the exact flux carry and next IDs.
[Sampling and ledger conventions](DISTRIBUTED_MIXED_HALL_RESERVOIR.md).

### Profiled face flux

Use `source_flux_profiles` to vary the injection rates independently. It
follows the same species and `(low, high)` order as `sources`. Supply
`nothing` for any face that keeps its constant rate.

```julia
source_flux_profiles = (
    ((times = (1, 2, 3, 4), multipliers = (1, 0, 1)), nothing),
)
```

A profile has one nonnegative multiplier for each interval between
successive nonnegative, strictly increasing times. It is constant on
each half-open knot interval and zero outside the supplied window.
Integer, rational and Float16/32/64 inputs retain their exact represented
values. The multiplier scales only the configured flux rate. It leaves the
sampled velocity law and marker weight unchanged. A profile of zeros
creates no births and uses no draws. When all entries are `nothing`,
the model uses the original constant-source configuration.

The exact source clock accumulates accepted represented durations. On
`[t₀,t₁]` a profiled face adds `rate * (F(t₁)-F(t₀))` to its carry,
where `F` is the integral of its multiplier. The ordinary birth and
population caps apply before the field advance. A profiled birth uses
the same per-ID uniform draw `u` as a constant source. If
`E=F(t₁)-F(t₀)`, it is born at the earliest time whose dose since
`t₀` reaches `(1-u)*E`. It drifts for the exact time remaining to `t₁`.
Prefix integration and inversion include every crossed interval. In the
example, a step from 0 to 4 and a draw of `1/2` choose birth time 2 at
the start of the flat dose interval. A rejected collective step leaves
the accepted source clock, carry, IDs and fields unchanged.

## Checkpoint and restart

Call `save_mpi_checkpoint(dir, sim)` and `load_mpi_checkpoint!(sim, dir)`
collectively on the simulation's communicator. The destination simulation must
match the saved particle shape, grid precision, geometry, electron closure,
projection and boundary controls, and ordered species charge and mass values. Its
prior time, fields and local particle counts can differ.

The default restore requires matching physical pencils. Use
`load_mpi_checkpoint!(sim, dir; repartition=true)` when the destination
uses different rank ranges or a different rank count. On a changed
layout one reader checks and decodes each old shard. It sends only
magnetic and evolved-pressure intersections and the particles belonging
to each new owner. The destination checks its complete field cover and
appends records in source-shard and stored marker order within each
species. The global particle IDs and exact reservoir phase retain their
values. To save a checkpoint on the changed layout, use a different
directory from the source checkpoint.

The checkpoint stores the accepted magnetic field, evolved pressure
when configured, owned particle records, clock, and exact last field,
thermal, and ion work and exit report. It also stores the exact global
ion inventory. A synchronized step-zero state has no last report.
CIC uses schemas 1–4. Schemas 1 and 2 cover absorption and injection,
respectively. Schemas 3 and 4 also bind the capped field-aligned
coefficients and preserve the exact conductive and boundary heat receipts.
TSC uses schemas 5–8 in the same order and binds the folded-x stencil
policy. Same-layout and repartitioned restore use the same manifest and
rank checksums.
With an active affine flux, schemas 9–16 retain the corresponding particle
and closure policy plus exact heat phase. The manifest checks the last
step's exact directional stage quadrature and independently verifies
analytic cumulative net work for the affine faces. The older inward and
outward stage sums are retained as measured aggregates. Their individual
values across sign changes depend on the accepted step partition.
[Aligned thermal law](DISTRIBUTED_MIXED_HALL_OPERATORS.md#coupled-scalar-electron-pressure).
Profiled injection uses schemas 17–24 for the same injection shape,
thermal and affine-flux combinations as the even schemas 2–16. Both
layouts bind the exact face profiles together with the reservoir configuration,
elapsed source time, carry and IDs. An active relaxing Robin bath adds 24 to
the corresponding schema ID and retains the same exact heat-phase ledger.
An active field controller adds 48 to the schema ID (schemas 49–96 mirror
1–48). The manifest binds `max_levels` and the four tolerances. The
reader checks the saved level against `max_levels`, `segments = 2^level`,
the exact discrepancy gates and the directional heat quadrature over
`2^(level+1)` intervals. A controlled simulation restores only
controlled checkpoints, and a default simulation only schemas 1–48.
Constant-source checkpoint schemas
retain their existing fields. Continuation uses the bound Xoshiro runtime.
The reader recomputes the carry and last birth counts from exact
integrated face flux, verifies global ID
uniqueness and checks that all live IDs precede the saved next indices.
Restore reads magnetic fields and evolved pressure unchanged and derives
the ion moments, Ohm electric field, current and isothermal pressure.
It checks the global ion inventory, the reported endpoint energies and
the accepted magnetic constraints before publishing one complete replacement
state.

Use a shared filesystem and exclusive access to the checkpoint
directory. Every rank file is checksummed. The root publishes the
checksummed manifest only after all rank files have closed, so a
recoverable failure before publication leaves the prior checkpoint
available. Failure while cleaning a superseded generation is reported
after the new generation has published. These files use trusted Julia
Serialization.

Finite material laws and device execution remain open. MPI qualification
should cover independent
one-rank/serial comparisons, unequal-width and corner migration, exit at
the endpoint, invariant birth samples across rank layouts, exact particle
and thermal ledgers, a profiled birth spanning multiple knots or a
flat-dose tie, zero-exposure preservation and changed-profile rejection,
an oblique aligned-heat front across an unequal pencil boundary, TSC gathers and moments at both x endpoints and across
transverse owner boundaries, checkpoint continuation on the same or changed
layout with each shape and closure, rejection of corrupted or mismatched
checkpoints, late collective rollback, controlled step-doubling levels
and complete-call cost.
