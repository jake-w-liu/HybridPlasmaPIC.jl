# Transverse conductive layer for Yee electromagnetic PIC

`YeeElectromagneticPIC` can absorb transverse waves in a graded layer while
advancing the actual charged particles and their three deposited currents.
The model retains a closed 1D PEC grid. Particles start inside the domain.
The layer also composes with passive terminal capture, passive drift capture,
prescribed, scheduled and thermal inflow, and the stationary `:specular` and
`:mixed` reflecting walls. Relativistic reflecting walls can use the layer
with lossless reflection, passive proper-normal restitution or stationary
Maxwell–Jüttner emission. [Particle boundary policies](YEE_TERMINAL_CAPTURE.md).

```julia
grid = YeeGrid((64,), (1.0,))
state = YeeElectromagneticPIC(grid;
    shape = YeeTriangularCloud(0.05),
    c = 1.0,
    conductive_layer = (
        cells = ((8, 12),),
        peak_rate = ((16.0, 24.0),),
        profile = :cubic,
    ),
)
# Set finite transverse fields, with zero tangential E endpoints and zero Bx.
init!(state, particles)
step!(state, particles, 0.002)
layer = yee_electromagnetic_diagnostics(state, particles).conductive_layer
```

The pairs give the lower and upper thickness in cells and the peak attenuation
rate in inverse time. Each active side requires a positive thickness and rate.
The layers leave at least one interior cell. A disabled side uses zero cells
and zero rate. The default profile is `:quadratic`. The step must satisfy
`dt * max(peak_rate[1]...) / 4 < 1` and the model's existing clock, CFL,
rest-mode and particle-exit guards. The first successful positive step fixes
the timestep. Omitting the layer or disabling both faces selects the original
electromagnetic step.

## Charge and field coupling

Each layer half-step applies the implicit midpoint contraction
`(1-r)/(1+r)`, where `r = dt * rate(x) / 4`. It samples the same graded
profile at the nodes for Ey and Ez and at cell centers for By and Bz. Ex and
Bx keep their stored values in both half-steps.

The complete Boris–Yee step runs between the two half-steps. The first
particle kick gathers from the pre-damped field. The actual drift endpoints
and midpoint velocities determine the compatible longitudinal and transverse
currents. The final kick gathers from the sourced field before the second
damping half-step. The two damping half-steps leave charge and positions
unchanged. The continuous damping law removes physical field power
`dx * (sum(rate_E*(Ey^2+Ez^2)) + c^2*sum(rate_B*(By^2+Bz^2)))`,
using the corresponding sampled rate in each sum. The damped semidiscrete
system retains the base full-speed exit bound for surviving particles.

Only the longitudinal current enters the 1D continuity law and the Ex update.
The damping map adds no term to this law, to the discrete magnetic divergence,
or to the free-plate charge. The base map's field and current rounding still
applies. The transverse conductivity and magnetic attenuation are artificial
sinks for this 1D wave layer. The terminal policy accounts for one stationary
cloud-to-plate transfer after the complete live step. The drift policy applies
the transfer within the sourced interval and advances any survivors through
the remainder. The open policy also admits prescribed births at either
plate during the opening drift phase. General open particle boundaries,
CPML and multidimensional interfaces remain open.

## Relativistic reflecting walls

Set `relativistic=true` with `particle_boundary=:specular` or `:mixed`. The
relativistic Boris kicks use the first-damped and sourced fields,
respectively. The reflected current uses the incoming and outgoing
represented physical-velocity legs through their shared wall coordinate.
The layer operates on the transverse fields and carries no particle
charge or wall momentum.

The relativistic policies keep their single-contact and subluminal
admission rules. Passive restitution contracts normal proper momentum in
the stationary wall frame. The seeded thermal law samples the stationary
Maxwell–Jüttner outgoing flux. The wall diagnostic keeps signed momentum,
ideal heat, and signed velocity-rounding work where the law admits energy
exchange. Its represented transfer is distinct from the nonnegative
energy removed by the two layer halves. For event-free relativistic drift use
`relativistic=true, particle_boundary=:reject`. The opening kick uses
the first damped field. Both the exact and represented drift endpoints
must stay strictly between the plates. A rejected step leaves the
opening state and the accepted loss and work history intact.

## Relativistic particle capture

`relativistic=true` also admits single-particle terminal or drift capture.
The exact crossing time comes from the first-damped, first-kicked
trajectory. The plate removes the full charge cloud, receives the physical
relativistic momentum, and accepts only passive energy transfer including
the longitudinal death work. That work has its own bracket and contributes
to the layer ledger's source work. See [relativistic capture](YEE_TERMINAL_CAPTURE.md#relativistic-capture).

## Exact field ledger

For every affected stored sample, the receiving face gets the exact decrease
in its represented field energy. Use the Yee metric `dx/2` for E and
`c^2*dx/2` for B. Each half-step contributes to the same pair of face
receipts. Source work uses the actual integrated particle current and the
electric fields immediately before and after the central sourced map. A
positive value transfers energy out of the field. The final damping operation
is outside the live work interval. Both capture policies add a separate
longitudinal death-work bracket. Drift capture uses the electric endpoints of
each live segment for its own work bracket. Grouped captures use a single
combined longitudinal transfer per tied time and work against its shared
electric midpoint.

The exact signed field defect is the physical field-energy change plus both
faces' damping loss and source work. Over an accepted run,

```text
U_current + sum(cumulative_face_loss) + cumulative_source_work
    - initial_field_energy = cumulative_field_defect
```

The diagnostic reports each ledger's last-step and cumulative values.
Call `init!` after reseeding fields to reset the ledger to the new field energy.
The signed defect includes the difference between physical and modified
Yee field energies and represented stepping errors. The ordinary particle
energy-defect and physical total-energy diagnostics retain their original
meanings.

## State and validation

Fields, particles, time and ledger publish together after complete validation.
A rejected step leaves the completed public state intact. Scratch uses the
existing Yee field candidate and one private pre-damped field buffer. Drift
capture can use one alternate field buffer for successive live segments.
The rate factors are shared by both half-steps and reused for the same timestep.

The model's checkpoint tag stays `:yee_electromagnetic_pic`. Active layers
in the classical event-free model require schema 3, which records the profile, destination
precision rates and exact ledgers. Event-free states with both faces disabled
use schema 2. Relativistic event-free states use schema 19 without a
layer and 28 with an active layer. Schema 28 replays the latest drift
from the undamped opening fields, positions and velocities. Restore
checks the three currents, two field damping halves, both Boris kicks,
closing fields and particles, source work and energy histories.
Terminal capture uses schema 4, single drift capture uses
schema 5, and grouped drift capture uses schema 6. Prescribed opening inflow uses
schema 7, and scheduled inflow with prescribed launch velocities uses schema 18.
Each can run with or without the layer.
Relativistic terminal and single drift capture use schemas 29 and 30
without a layer and 31 and 32 with a layer. Restore replays each latest
particle, field and plate transfer from its complete opening witness.
Classical stationary reflecting walls with an active layer use schema 17.
Relativistic lossless, passive
and thermal reflection with an active layer use schemas 25, 26 and 27.
Their unlayered counterparts use 20, 21 and 22. Reflecting restore replays
the latest drift and both kicks from its undamped opening snapshot,
including both damping half-steps and the separate face, source work,
field defect and wall transfer receipts. Restore
requires the same layer configuration, validates the cumulative field
balance, and detaches incoming values before publication. Both
`load_checkpoint!(state, particles, path)` and
`load_archive!(state, particles, path)` resume the completed state.

The implementation has source-level review. Charged propagation and use of
the layer in both polarizations, continuity inside the damping region, energy
and face budgets, late rollback, restart continuation, reflection and resource
measurements still need runtime qualification. Relativistic qualification
should compare each wall law with disabled and active layers, including
both polarizations, signed passive or thermal exchange, rejection after
initial damping, and raw and archive replay.
