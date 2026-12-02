# Terminal particle capture in bounded Yee electromagnetics

`YeeElectromagneticPIC` can retire one particle into an isolated conducting
plate at a synchronized step boundary. It evolves both transverse
polarizations and all three velocity components on a closed 1D Yee grid.
It uses the same fixed external timestep, Maxwell CFL, and rest guards as
the [bounded electromagnetic map](BOUNDED_PARTICLE_COUPLING_PLAN.md#event-free-1d3v-electromagnetic-source-candidate).

```julia
state = YeeElectromagneticPIC(grid;
    shape=YeeTriangularCloud(0.0625), particle_boundary=:terminal_capture)
init!(state, particles)
step!(state, particles, dt)
capture = yee_electromagnetic_diagnostics(state, particles).terminal_capture
```

Every live center starts strictly inside the domain. A capture requires
`x + dt*uₓ` to equal the left or right plate exactly, interpreting the
stored position, resolved timestep and first Boris half-kick velocity
as exact values. Earlier and tied contacts reject the candidate. An
interior drift still needs a strictly interior stored endpoint, and each
survivor retains the event-free clearance guard. The completed Boris kick
must have an incoming normal velocity. These rules define capture in the
discrete split map. They provide no certificate for the first contact or
passivity of a continuous electromagnetic trajectory.

## Particle and field balance

The live population contributes all three current components before removal.
The longitudinal row integrates the cumulative cloud displacement. Both
transverse rows integrate the actual live cloud between the stored start
and the plate, using the full drift duration and respective transverse
velocity. Tangential PEC current entries stay zero. The terminal part of
the Boris kick completes with the field from this live-current map.

At this point the stationary cloud transfers wholly to the selected plate.
For signed charge `Q=q*w` and edge cumulative `A_e`, the death impulse is
`Q*(Bside-A_e(wall))`, with `Bleft=0` and `Bright=1`. Its nodal divergence
accounts for the removal of the complete cloud, including its endpoint
tails, and the addition of its charge to the free plate. There is no
tangential displacement during this transfer. The longitudinal electric
row applies this separate impulse; the transverse electric and magnetic
fields carry through. The Gauss diagnostic uses both current free plates,
and it reports the stored residual without projecting the field.

The plate receives the three components of `m*w*v` and the signed energy
`m*w*sum(abs2,v)/2 + Wdeath`. The actually represented death electric
endpoints and impulse determine `Wdeath`. A negative total rejects the
candidate. The wall momentum receipt covers the transferred particle
momentum. It does not include stress on the field or conductor supports.

`terminal_capture.last` is absent on a step without capture. Its event
contains the population, particle ID and tag, source, incoming velocity
and plate. Diagnostics expose the death-row rounding residual, separate
live and death work, and signed field and total energy defects. If
`ΔK` and `ΔU` are the live particle and physical field energy changes,
the receipts are

```text
field defect = ΔU + live work + death work + layer loss
particle transport defect = ΔK + captured kinetic energy - live work
total defect = field defect + particle transport defect
```

The [optional transverse conductive layer](YEE_TRANSVERSE_CONDUCTIVE_PIC.md)
keeps its two damping maps and per-face loss accounting. With terminal
capture enabled, its field budget includes both current work terms.
`last_impulse` holds the once-rounded sum of the two represented
longitudinal impulses and the two live transverse impulses. The separate
work brackets remain authoritative because the two sources use different
electric endpoints.

## Storage and restart

Use ordinary resizable particle vectors. Capture preserves the surviving
particle order, IDs, tags, particle objects and component-array identities.
The synchronized transaction stages the fields, population removal, work,
plates and clock before publication. Just as in the event-free model,
concurrent mutation, concurrent stepping and external changes to the
underlying write permissions are outside the transaction contract.

The terminal policy uses schema 4 in raw checkpoints and checksummed
archives. Restore checks the policy and layer configuration, fixed clock,
live and captured source inventory, derived plate charges, wall receipts
and both endpoints of the last field-energy balance before publication. The original event-free
schemas 2 and 3 remain available for their matching configurations.
Earlier-in-step or simultaneous capture, continuous event localization,
sheaths, re-emission, and moving or external-circuit walls remain open.
Runtime numerical, restart, compiler and resource qualification for the
terminal policy remains pending.
