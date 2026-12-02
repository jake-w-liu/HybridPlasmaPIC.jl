# Live ions on mixed Hall pencils

`distributed_mixed_hall_pic` advances a D2/3 hybrid PIC state on CPU
pencils. Each rank stores complete SBP x lines, a transverse tile, and
the ions owned by that tile. The two x faces absorb outgoing ions.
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
sim = distributed_mixed_hall_pic(op, physics, local_ions, B)
step!(sim, 1e-4)
state = mixed_hall_pic_state(sim)
```

The constructor detaches the seed particles, routes them to their owners,
projects the initial magnetic field, and recovers the ion moments and the
Ohm fields. Use `EvolvingElectrons` with an independent positive `pressure`
pencil and a pair of `electron_inflow_pressure` values to evolve electron
pressure. The magnetic `targets` and `sat_speeds`, interior
`electron_conductivity`, and boundary `electron_thermal_bath` use the
fixed-moment API. Each simulation exclusively owns its own operator scratch.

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

Particle injection, finite material laws, checkpoint/restart, and device
execution remain open. MPI qualification should cover independent
one-rank/serial comparisons, unequal-width and corner migration, exit at
the endpoint, exact particle and thermal ledgers, late collective
rollback and complete-call cost.
