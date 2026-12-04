# Adaptive Yee electromagnetic particle in cell

`AdaptiveYeeEMPIC` couples CPU Float32 or Float64, 3D3V nonrelativistic
particles to electromagnetic fields on an
[adaptive Yee topology](ADAPTIVE_YEE_TOPOLOGY.md). Long-lived state includes
positions, velocities, weights, species charge and mass, IDs and tags,
electric edge integrals, magnetic face fluxes, and extensive nodal charge.
The constructor copies the input particles. `adaptive_yee_particles(model)`
returns detached snapshots.

```julia
using HybridPlasmaPIC

mesh = CartesianAMRHierarchy((3, 3, 3), (1.0, 1.0, 1.0), ((0, (2, 2, 2)),);
                             periodic=(true, false, true))
coupling = AdaptiveYeeCoupling(mesh)
ions = ParticleSet{3,Float64}(1; q=1.0, m=4.0)
electrons = ParticleSet{3,Float64}(1; q=-1.0, m=1.0)
ions.x[1][1], ions.x[2][1], ions.x[3][1] = 0.4, 0.5, 0.5
electrons.x[1][1], electrons.x[2][1], electrons.x[3][1] = 0.6, 0.5, 0.5
model = AdaptiveYeeEMPIC(coupling, [ions, electrons])
step!(model, 0.2 * maxwell_cfl(model))
budget = adaptive_maxwell_diagnostics(model)
```

The default initial electric field comes from the original bulk Gauss
equation. An explicitly supplied `electric` must satisfy the same bulk
rows before it rounds. An optional `magnetic` supplies face fluxes and
must satisfy the PEC normal field constraint. Diagnostics show its actual
magnetic Gauss content. The optional uniform `background_density` integrates
against the exact nodal shape and participates in charge balance without a
current. Fully periodic topology requires exact total neutrality.

## Fixed permittivity and permeability

Pass `permittivity` and `permeability` to set positive, nondispersive
relative coefficients on the Maxwell mesh. Each keyword accepts a scalar,
a Cartesian diagonal triple ordered as `(x, y, z)`, or a vector of either
in canonical leaf order. The default is one, and the solver copies the
profiles. Equal-component triples canonicalize to scalars. On the mesh above, for example, this assigns two
permeability regions separated at `x = 1/3` and a uniform permittivity.

```julia
mu_r = [lower[1] >= 1//3 ? 2 : 1 for lower in mesh.lower]
model = AdaptiveYeeEMPIC(coupling, [ions, electrons];
                         permittivity=3//2, permeability=mu_r)
```

If either coefficient has unequal diagonal components on any leaf, both
field forms integrate the same affine Whitney E and Raviart–Thomas B fields
that the particles gather. For example, set `permittivity=(2, 3, 4)` with
the `mu_r` profile above. This mode requires zero conductivity and uses
nested Maxwell field schema 3. Particle and mesh checkpoint envelopes retain
their existing policies.

The same free charge and live particle current drive the Maxwell update.
Bulk electric Gauss uses the permittivity-weighted displacement Hodge.
Ampère applies the reciprocal-permeability magnetic Hodge, while Faraday
and the magnetic divergence still act on oriented B flux. The particle
gather evaluates physical E and B from their cochains. It uses the same
Lorentz force on either side of a material interface.

The weighted Maxwell energy pairs the actual geometric current impulse
with the midpoint electric cochain. Diagnostics expose the detached
`constitutive` profiles when either coefficient differs from one.
`electric_energy`, `magnetic_energy`, `modified_energy` and `mesh_work`
use those coefficients. The reported total-energy defect includes the
actual particle kinetic change and field publication roundoff. The configured
coefficients determine `maxwell_cfl(model)`.
The model treats these profiles as fixed. Particle collisions with material
regions and independent interface transmission and self-force qualification
remain open.

## Ohmic material

For isotropic material, pass `conductivity` as a finite nonnegative scalar or
vector in canonical leaf order. It weights geometric electric Hodge blocks
independently of permittivity. For example, on the same mesh this makes the cells on one
side of the material interface conductive.

```julia
sigma = [lower[1] >= 1//3 ? 1//8 : 0 for lower in mesh.lower]
model = AdaptiveYeeEMPIC(coupling, [ions, electrons];
                         permittivity=3//2, permeability=mu_r, conductivity=sigma)
```

The same particle flight produces the same charge-conserving Whitney current
impulse for a given path. The free-edge Ampère solve also includes the
Ohmic impulse from the midpoint electric field. Its oriented nodal incidence
updates a separately stored material charge, initially zero and exactly
neutral in total. Particle, background and PEC collector charge must match
`prescribed_charge` at synchronized boundaries. The reported `charge` and
bulk Gauss use the sum of `prescribed_charge` and `material_charge`.

`last_current_work` is total current work. `last_particle_current_work`
and `last_joule_work` give the two contributions, with Joule work
nonnegative. The particle work defect compares kinetic change with particle
current work. `last_modified_total_energy_defect` includes physical Joule
loss, while `last_modified_total_energy_defect_after_joule` accounts for
that loss separately. Grouped steps expose `subcycle_joule_work`,
`subcycle_joule_work_by_interval` and `subcycle_particle_current_work`.
A late failure leaves both charge components and their receipts at the
preceding synchronized boundary.

## Synchronized regridding

`regrid!(model, mesh)` admits a canonical balanced 3D hierarchy with the
same base counts, domain, precision and boundary mask. Both refinement and
coarsening can change the local leaf layout. The particle positions,
velocities, identities and weights stay fixed. The new field owner redraws
the uniform background and deposits the same particles on its new nodal basis.
Refinement inherits permittivity, permeability and conductivity. A
coarsening leaf can cover several old leaves when their coefficients agree
exactly. A proposal that
would mix distinct material regions is rejected before publication.
An equal hierarchy returns without reconstruction.

The transfer integrates the old tangential Whitney electric field on the
new edges and the old Raviart–Thomas normal magnetic field over the new
face tiles. Exact tetrahedron intersections choose one old trace on
coincident interfaces. The implementation checks the new curl against
an independent transfer of the old curl on every face. It also checks
periodic magnetic fluxes and the volume-remapped integral of magnetic
divergence on each new leaf. An exact nodal-gradient correction matches new
bulk Gauss through the destination's weighted displacement Hodge and
preserves that curl. An Ohmic remesh redeposits the physical particle source
and transfers the material cochain separately. Each material charge stays
in its original bulk or PEC face, edge or corner stratum. Bulk Gauss uses
both charges after transfer. The terminal field rounding remains observable in the represented diagnostics.

The global clock, fixed duration, and previous physical-step work and wall
records survive regridding. The old fixed duration must fit the new field
bound. Failure leaves the original topology and fields intact. Diagnostics
after the first change report `regrid_count`, cumulative signed `mesh_work`,
and `last_regrid`. The receipt shows the field energy before the change,
after geometric transfer, after Gauss correction, and after rounding.
All four values use the same step-size correction for modified field energy.
The particle kinetic energy is unchanged by the mesh transaction.

## Select the hierarchy from the fields

Call `adapt!` at a synchronized boundary to select a hierarchy from the
current fields:

```julia
adapt!(model; refine_threshold=0.05, coarsen_threshold=0.01,
       max_level=2, buffer=1, max_leaves=2048)
```

The indicator takes exact component extrema of Whitney E and speed-scaled
Raviart–Thomas B at the vertices of each leaf's fan tetrahedra. These
reconstructions are affine on each tetrahedron, so their component extrema
occur at its vertices. A leaf combines its range with the original ranges
of its face neighbors, including across periodic seams. Its score is the
largest of the six component ranges. Thresholds have the units of the
normalized electric field amplitude. This is a field oscillation indicator.

Complete sibling families can coarsen when the combined descendant score
is at or below the coarsening threshold. Remaining leaves above the
refinement threshold are tagged up to `max_level`. A same-level buffer
wraps on periodic axes and clips at physical walls. Cartesian 2:1 closure
also accounts for edge and corner neighbors. The completed tree must fit
`max_leaves`, using the base leaf count plus seven leaves per refinement.
`max_level` must accommodate the current deepest leaf. The thresholds
are nonnegative and separated, with both zero allowed.

The resulting hierarchy uses the same transfer and mesh-energy ledger as
`regrid!`. If the current fixed duration is at or above the proposed field bound,
the proposed mesh would merge distinct material regions, or completing
the hierarchy would exceed either budget, the transaction rejects. An unchanged proposal leaves the regrid ledger untouched. After
an accepted change, `maxwell_cfl(model)` reports the new field bound. The
caller chooses when to evaluate the indicator, so a restart needs only the
saved physical state and hierarchy.

## Coupled step

Each step applies a Boris half-kick using the old fields. The resulting
half-step velocity supplies a straight drift. The model retains the
represented displacement and any periodic winding when it deposits the
Whitney current and both endpoint charges. That current drives the free-edge
Ampère update in the same synchronized Maxwell step. The final Boris
half-kick gathers the proposed represented endpoint fields. Particles,
fields, source charge and receipts publish together after every check.

The magnetic gather uses the Raviart–Thomas shape on the same conforming
face fans as the Whitney electric gather. The tetrahedron face fluxes
commute with the lifted electric curl, share their normal trace and
distribute the leaf divergence by volume. The construction also reproduces
constant magnetic fields. Particle tangential electric work pairs with
the same lifted current that enters Ampère's law.

Periodic axes permit winding. The default `particle_boundary=:reject`
requires strictly interior ideal and represented particle endpoints on
PEC axes. A wall encounter rejects the entire step. This model uses the
constant-step Maxwell field bound, and positive steps retain the first represented
duration. Choose the duration for the actual coupled motion and resolve
the particle and field scales separately.

Diagnostics distinguish signed current work, publication roundoff work
and the particles' actual kinetic change. Their combination reports the
modified total-energy defect for the accepted step. The initial diagnostic
has no accepted step size, so its reported field energy uses zero step-size
correction. The staged current satisfies exact all-node continuity and the
original bulk Gauss-change and field-work identities. Endpoint rounding
remains visible in the represented diagnoses.

## Global coupled substeps

Use `step!(model, 2h; substeps=2)` to advance the whole adaptive hierarchy
and all particles over two equal inner intervals. The represented requested
duration must divide exactly into a positive representable `h` of the mesh
precision, below `maxwell_cfl(model)`. When the model has already advanced,
`h` must equal its existing fixed interval. The number of inner intervals
may change between batches.

Every interval recomputes both Boris half-kicks, periodic or wall-resolved
flight, endpoint charge, Whitney current, and the Maxwell candidate. Its
starting fields and particles are the previous represented candidate.
Its current and field still satisfy the per-interval continuity, exact
Ampère bulk Gauss-change and modified-energy work checks. The contact cap
applies to each inner step. The solver stages all intervals and publishes
only the final particles, fields, charge and receipts. Failure at any
interval leaves the previous synchronized state intact.

The public clock uses repeated represented additions of `h`. The step
counter counts inner intervals, and the existing work, field-rounding,
kinetic and wall diagnostics describe the final one. `last_subcycle`
gives the last batch's starting clock, full duration and count under
`field`, initial and final modified field and kinetic energies, and
per-interval work and wall events under `inner`. It records represented
ending coordinates as a geometry witness, including all three axes for a
particle that contacts a thermal wall.
Current, rounding and kinetic changes telescope across the batch. Manual
and automatic regrids keep the physical-step receipts and record subsequent
mesh work separately. The stored `h` must still fit the new field bound.

The additional receipts use checkpoint schema 5 until another successful
ordinary step replaces them. Thermal and capture walls record the grouped
history in their own schemas. Restore validates the inner clock and totals,
rechecks saved contact geometry and the last interval's actual ending
positions, and matches the final modified field energy after applying any
subsequent mesh work. The standard single-step schemas remain available.
This advances all leaves at a common interval. Per-leaf time steps,
interface-current synchronization and subcycling across a regrid inside an
interval remain open.

## Specular PEC particle contacts

Pass `particle_boundary=:specular` to reflect particles on the conducting
faces. This mode admits repeated contacts during one drift. It unfolds each
PEC axis independently, groups equal contact fractions, and reverses all
incident normal components together. At an exact endpoint contact the
reflection precedes the final Boris half-kick. At a starting wall an outward
drift reflects immediately after the first half-kick. A stationary normal
component carries no contact event. Periodic coordinates remain canonical
at synchronized endpoints and retain their winding inside the path.

The model deposits every reflected leg through the shared Whitney current.
The whole path contributes its initial and final nodal charge once each.
Internal contact charges cancel, and the path carries no charge through
the conductor. The closed PEC endpoint gather uses a deterministic interior
tetrahedron trace. A strictly interior ideal endpoint that rounds onto a wall rejects.

`max_wall_contacts=4096` bounds the total incident PEC faces per step,
including contacts of zero-weight particles. A simultaneous corner event
counts each incident face toward the budget. Budget exhaustion rejects
the whole step. The diagnostics report the grouped `wall_events`, the
total face count, and `wall_impulse` as signed normal reaction components
in lower/upper order for each axis. The kinetic work of the stationary
specular wall is exactly zero.

## Passive PEC particle restitution

Pass `particle_boundary=:restitution` with `normal_restitution` set to the
lower and upper face coefficients for each of the x, y and z axes. For
example, `normal_restitution=((1//2, 3//4), (1, 1), (1, 1))` damps normal
velocity at the two x faces of a mesh with a conducting x axis.
Coefficients are finite integers, rationals, or `Float32` and `Float64`
values in `[0, 1]`. Periodic axes require unit coefficients.
The default coefficient is one at every face.

During the drift, a wall changes the incident normal velocity from `v⁻` to
`v⁺ = -εv⁻`. The exact flight clock processes simultaneous faces at one
time and leaves tangent velocities unchanged. A zero coefficient stops
motion along its axis for the remainder of that drift. Tangential motion,
including periodic winding, continues. A contact at the end of the drift
changes the normal velocity before the final Boris half-kick. The same
face budget, closed endpoint gather, and exact current continuity checks
apply. Current follows the successive flight segments, and the closed
drift transfers no charge through a conducting face.

For each incident normal the wall receives impulse `mW(v⁻ - v⁺)`,
where `mW` is the macroparticle mass. Its work on the particle is
`mW(v⁺² - v⁻²)/2`, summed as `wall_work`. Velocities during the flight
are exact, and rounding the outgoing velocities at the end of the drift
contributes separately to `wall_velocity_roundoff_work`. The diagnostic
`particle_work_defect_after_wall` subtracts both terms from the stored
particle kinetic-energy change minus the electric current work.

## Diffuse thermal PEC particle contacts

Set `particle_boundary=:thermal`, a nonnegative integer `wall_seed`, and
`wall_temperature` in x, y, z order. Each axis contains its lower and
upper face, and each face holds a triple of Cartesian thermal energies
`(kBTx, kBTy, kBTz)` in simulation units. All three components on a PEC
face must be positive and finite. Periodic faces use zero components.
For a domain with periodic x and z and conducting y, one configuration is

```julia
unused = ((0, 0, 0), (0, 0, 0))
y_walls = ((1//4, 1//4, 1//4), (1//5, 2//5, 1//5))
model = AdaptiveYeeEMPIC(coupling, [ions, electrons];
                         particle_boundary=:thermal,
                         wall_temperature=(unused, y_walls, unused),
                         wall_seed=17)
```

A particle reaches the first exact outward contact along its flight. At
that point every PEC face containing the contact is resolved together.
This includes a face where the particle was resting before reaching an
edge. A contacted normal draws a positive Rayleigh speed with scale
`sqrt(kBTnormal/m)` directed inward, the flux-weighted Maxwellian law.
Each free component draws an independent centered Gaussian with variance
equal to its mean temperature over the touched faces divided by the
species mass. The edge and corner temperature average defines this
model's simultaneous-contact policy.
[Diffuse reflection and flux sampling](https://www.colorado.edu/lab/ngpdl/media/11#page=79)

The grouped sample acts at the start or the end of a drift when it hits
there exactly. Each outgoing normal must remain finite and strictly
inward in model precision. If it rounds to zero or the contact budget
is exhausted, the whole step rejects. The represented sample drives
the remaining exact flight and its Whitney current. Particle identity,
weight and charge persist. Sampling uses an independent stream keyed
by the configured seed, inner step, population and particle position in
the owned ordering, particle ID, and group ordinal. Repeating a failed
step repeats its samples on the same Julia runtime and platform.

Each contact records its exact point and time fraction and the represented
incoming and outgoing velocity. The wall receives the vector reaction
`mW*(v_in-v_out)`, and the heat it absorbs is
`mW*(|v_in|²-|v_out|²)/2`. The wall can supply or absorb energy.
`wall_vector_impulse` and `wall_heat_by_face` report these signed amounts
in lower/upper order for each axis. Each constrained component goes to
its own face, and each unconstrained component is shared equally across
the touched faces. This is a face-accounting convention for a grouped
event. `wall_heat` sums the face heats and equals `-wall_work`.
The work receipt uses the represented samples directly, so there is no
separate end-of-drift velocity rounding term. Use
`particle_work_defect_after_wall` to remove the wall's contribution to
the kinetic change before comparing with the electric current work.
For grouped stepping, `subcycle_thermal_wall` gives the contact count,
vector impulse and heat per face summed across every inner interval.

## Independent stationary PEC face laws

Set `particle_boundary=:mixed` and supply `wall_laws` as the lower and
upper entries of the x, y and z axes. Use `nothing` for each periodic
face. A PEC face accepts `:specular`,
`(law=:restitution, coefficient=e)` for `0 ≤ e ≤ 1`, or
`(law=:thermal, temperature=(Tx, Ty, Tz))` with positive finite
Cartesian thermal energies. Set a common `wall_seed` when a diffuse face
is present. Each face takes only its own parameters.

```julia
model = AdaptiveYeeEMPIC(coupling, [ions, electrons];
    particle_boundary=:mixed,
    wall_laws=(
        (:specular, (law=:restitution, coefficient=1//2)),
        ((law=:thermal, temperature=(1//4, 1//2, 1//4)), :specular),
        (nothing, nothing),
    ),
    wall_seed=17)
```

In this example x and y conduct and z is periodic. At a simultaneous
contact, each outward specular or restitution normal uses its own law.
Each geometrically touched diffuse face draws its own inward Rayleigh
normal. A resting or inward passive face remains constrained and keeps
its normal velocity. Only components free of all touched PEC normals
are eligible for the other diffuse draws. Their Gaussian variance is
the mean temperature of the diffuse faces in the group divided by the
particle mass. A group with only passive or specular contacts leaves
those free components unchanged.

Each applied face consumes one contact from the common step budget.
The exact event clock and Whitney current treat the ordered legs as
one closed path. An exact passive normal departure drives the next
leg, and diffuse samples drive the flight at represented precision.
The final conversion before the closing Boris kick accounts separately
for the signed velocity rounding of any exact passive departures.

Each constrained component's impulse and signed heat belong to its
own face. Diffuse faces share a free component's impulse and heat
equally. The sum of face heats is `wall_heat`, with positive heat
received by the walls and `wall_work=-wall_heat` on the ions.
`wall_velocity_roundoff_work` records the final storage correction,
and `subcycle_mixed_wall` totals these ledgers across accepted inner
steps. Tangentially moving walls, capture and inflow use their own
particle policies.

## Tangential motion of thermal material

The optional `wall_velocity` profile gives Cartesian velocities in the same
lower/upper face order as `wall_temperature`. Each PEC face accepts two
tangential components. Its normal component and all components on periodic
faces must be zero. Values must remain finite at model precision, and
nonzero components must survive conversion. A zero profile uses the
stationary boundary policy.

For the conducting y faces in the example above, set
`wall_velocity=(unused, ((1//4, 0, 0), (-1//4, 0, 0)), unused)` to give
the walls opposing x velocities. The PEC planes stay in place. For each
free velocity component, the wall adds the arithmetic mean of that
component across the contacted faces to the centered represented
Gaussian sample and rounds the sum in model precision. Constrained
components keep their individual inward Rayleigh samples. The drift
and deposition use the same represented outgoing velocity.

Each face receives the same share of lab-frame kinetic energy and
reaction impulse as in the stationary policy. The mechanical energy
received by the face is its velocity dotted with its assigned impulse.
`wall_mechanical_energy_by_face` and `wall_mechanical_energy` report the
signed mechanical gain. The heat fields report the remainder, namely the
lab-frame gain minus mechanical gain. The identity
`wall_work == -(wall_heat + wall_mechanical_energy)` keeps the particle
work defect tied to the total lab-frame change. These diagnostics are
also available in the corresponding grouped wall report, with the same
sign for both gains.

## Absorbing PEC particle contacts

Set `particle_boundary=:capture` to collect particles at conducting walls.
At least one axis must have PEC faces. Initial particles and all survivors
remain strictly inside the conducting axes. Periodic coordinates use the
usual half-open representation. After the first Boris half-kick, the
straight drift ends at the first exact PEC intersection, including an
arrival exactly at the end of an interval. A collected marker has no final
half-kick. Simultaneous face, edge and corner contacts use exact time
fractions and ordered population and source slots. Each incident face
counts toward `max_wall_contacts`, while each collected marker is removed
once.

The live path deposits the same exact Whitney edge impulse used by the
other particle policies. Its terminal nodal shape is retained as fixed
collector charge. On a PEC boundary face the contributing barycentric rows
contain only its fixed vertices. The endpoint shape therefore transfers
directly from particle to collector with no extra edge current. The
sourced charge comprises the background, surviving particle loads and
collector loads. The current verifies exact continuity on every node
before the original bulk Gauss-change and Maxwell work checks. The
grounded tangential electric and normal magnetic constraints still apply,
and the prescribed collected charge is reported separately from the
field's boundary displacement charge.

Each impact retains its exact location and time fraction, source slot,
ID, tag, weight and incident velocity. The collector receives the signed
macrocharge, represented incident momentum and incident kinetic energy.
An impact at multiple faces divides these receipts equally among its
touched faces. Diagnostics expose interval and cumulative collector
amounts under `collected`. The signed `wall_work` is the negative of
incident kinetic energy, and `particle_work_defect_after_wall` removes it
from the comparison with electric current work. `subcycle_capture` reports
those receipts across the last grouped step.

Manual regrid and completed-boundary adaptation retain the canonical
surface points and redeposit their net charges on the updated PEC
vertices. No remap is applied to the particle inventory or historical
wall amounts. Grouped stepping stages every inner field, survivor and
surface update privately and publishes only the completed batch. A
failure leaves the previous fields, particles, surface and clock intact.

### Select collecting faces

Use `collector_faces=((xlow,xhigh),(ylow,yhigh),(zlow,zhigh))` with
Boolean entries and `:capture` or `:open`. A true entry admits collection
at that PEC face. Periodic entries must be false. A resident or newborn
that reaches a false entry rejects the complete step. At a tied edge or
corner, every reached face must be selected. The usual exact trajectory
and cochain are retained for an admitted group.

Emission can use PEC faces independently of this selection. The default
collects on every PEC face. Schema 19 binds a restricted selector around
the existing collector, open or material checkpoint state. It verifies the
face amounts and each accepted contact on restore, including after regridding.

## Prescribed particle emission

Use `particle_boundary=:open` to keep the capture law and allow
`step!(model, dt; emissions)`. An emission row names an existing population,
a Cartesian position on PEC, an inward Cartesian drift velocity, a positive
weight and an optional tag. Initial IDs must be positive and globally unique.
The model assigns new IDs in input order above the initial maximum.

```julia
model = AdaptiveYeeEMPIC(coupling, [ions, electrons]; particle_boundary=:open)
launch = (
    (population=2, position=(0.0, 0.25, 0.375),
     velocity=(0.25, -0.125, 0.0), weight=0.01, tag=3),
)
step!(model, dt; emissions=launch)
```

This example uses a conducting x axis with the stated position on its
lower face. A corner or edge launch must point inward on every touching
PEC face. The launch velocity drives the first drift to the earliest exact
PEC contact or to the end of the interval. A contact at the interval
endpoint is included. Opposing, adjacent and simultaneous receiving faces
use the same first-contact rule as resident particles. Periodic components
may cross their seams before a contact. A survivor ends at a represented
interior point and receives the common closing Boris half-kick. A captured
newborn keeps its issued ID in both wall receipts and receives no closing
kick. During a grouped step, only the first inner interval receives the
prescribed source. Each touched launch or receiving face consumes one
place in the same per-inner contact budget as resident captures.

At opening, the collector loses the same signed nodal charge that the
particle gains at the wall. These cochains cancel pointwise and create
no instantaneous edge current. The live Whitney current transports
charge from the launch shape to the represented survivor endpoint or the
exact receiving wall site. A terminal launch credits its signed charge on
that site and divides its face amounts equally across tied receiving faces.
The net collector cochain retains capture minus emission, and regridding
redeposits those net amounts at the same physical PEC sites. The
prescribed source can supply either sign of charge from the wall.

The `emitted` diagnostic includes separate face transfer of launch
momentum and kinetic energy, latest source records and cumulative charge
and count. For the last inner interval, `wall_work` is launch kinetic
energy less incoming captured kinetic energy. A newborn captured on its
opening drift contributes no change to live kinetic energy. Its recorded
launch and incident kinetic energies are equal and cancel in wall work.
The path current still enters the field work balance. For a newborn
capture, the reported particle slot is the logical launch slot after the
starting resident rows, before any compaction. Grouped stepping reports
`subcycle_wall_work` across the completed group.

## Kinetic thermal inflow

An open collector can supply particles autonomously through a prescribed
thermal reservoir. Pass `thermal_inflow` when constructing the model. The
example below uses the lower x face and an existing population in slot 2.

```julia
thermal = (
    seed = 42,
    sources = (
        (population=2, axis=1, side=:lower, flux=0.125, weight=0.01,
         temperature=(0.01, 0.02, 0.02), drift=(0.125, 0.0), tag=4),
    ),
)
model = AdaptiveYeeEMPIC(coupling, [ions, electrons];
                         particle_boundary=:open, thermal_inflow=thermal)
step!(model, dt)
```

Each source uses a nonperiodic axis and side `:lower` or `:upper`.
`flux` is marker weight per unit physical face area per unit time. Use a
positive scalar flux or set
`flux=(times=(0, 1//4, 3//4), values=(0, 1//8, 0))`. A profile uses at least
two nonnegative, strictly increasing times and matching nonnegative flux
values. The model retains integer, rational, Float32 and Float64 knots
exactly. Flux is linear between consecutive knots and zero outside them.
A source's total supplied weight freezes at the last knot, even if its
final flux is positive. Scalar and profiled sources can share a reservoir.

The two tangential coordinates sample the full chosen face by default.
A source can set `patch=((a_lo,a_hi),(b_lo,b_hi))`, where `a` and `b`
are the two Cartesian tangent axes in increasing order. For example,
`patch=((1//4,3//4),(0,1))` on the lower x face of a unit box limits
launches to a strip in y and the full width in z. Each interval must be
finite, strictly ordered, enclosed by its tangential domain, and contain
at least one strictly interior coordinate at grid precision. Integer,
rational, Float32 and Float64 bounds are interpreted exactly. The two
keyed midpoint draws scale to the source intervals and round inside the
patch, including when an interval touches a PEC edge or periodic seam.
Explicit bounds for the whole face use the original full-face path.

The Cartesian `temperature` components are positive thermal energies.
Use a fixed triple or a piecewise-linear profile such as
`temperature=(times=(0, 1), values=((1, 2, 2), (2, 3, 4)))`.
A profile requires at least two finite, nonnegative, strictly increasing
knots and one positive Cartesian temperature triple per knot. The knot
times are exact and the temperatures at the knots are stored in grid
precision. A launch interpolates those values exactly at its inner
opening time `(k-1)*h`. Before the first knot and after the last knot it
uses the corresponding endpoint triple. Every birth in that source and
opening uses the same triple. The source's flux still controls its quota.

The inward normal speed follows the flux-weighted half-Maxwellian.
Tangential speeds follow centered Gaussian components shifted by optional
`drift` in increasing tangential-axis order. Use a fixed pair or a profile
such as `drift=(times=(0, 1), values=((0, -1//4), (1//2, 0)))`. A profile
uses finite signed tangential velocities and the same exact opening-time
interpolation and endpoint rules as temperature. Drift changes only the
mean tangential velocity. Its default is zero, and the default tag is zero.
No accepted draw depends on the current mesh
refinements, Julia task scheduling or the number of prescribed births.

Let `F(t)` be the exact flux integral from time zero to `t` and let `h`
be the fixed represented inner duration. The cumulative count per source
at inner step `k` is `floor(source_area * F(k*h) / weight)`. The area is
the exact product of the two interval widths, or of the tangential domain
lengths for a full-face source. For a scalar flux, the formula reduces to
`floor(k*h*source_area*flux/weight)`.
The difference from the preceding cumulative count launches as one cohort
at the inner opening. Knots inside that interval affect its quota without
creating additional event times. The fractional marker weight remains as
carry. Grouping the same intervals preserves their source timing and keyed
draws. At the first inner opening, explicit `emissions` precede
scheduled births. Thermal sources run in configuration order and each
source uses its cumulative birth ordinal. All launches receive IDs from
the same monotone namespace.

The optional positive `max_births` limits thermal launches per inner
interval and defaults to 4096. All launches and captures share the existing
face-contact budget. The original thermal draw resolves its earliest
contact, including a hit during the opening interval. An exactly interior
endpoint that rounds onto a PEC wall or an exhausted contact budget
rejects the entire call. A failed late inner interval rolls back earlier
intervals, IDs, source carry and wall receipts. The same step and source
configuration reproduce the same draw on retry.

Autonomous particles use the same opening current, collector transfers
and survivor closing kick as prescribed particles. `thermal_inflow` diagnostics
report exact per-source cumulative counts and weight carry, and detached
opening records for each inner interval in the latest accepted call.
`emitted` reports cumulative face and population transfers and the final
inner opening. `subcycle_wall_work` includes all launches and captures
in the group.

## Restart and supported scope

Raw checkpoints and checksummed archives store the synchronized fields,
particles, clock, work receipts, and background density. Restore checks
the original base, domain, boundary mask, speed, precision and background
density. The nested Maxwell checkpoint binds both exact constitutive profiles
in leaf order. For a saved regrid state, the destination's configured
material regions map onto the saved mesh before coefficient comparison. Restore recomputes nodal charge from the incoming particles
before publication. The saved topology supplies the metric, interpolation and
scratch data. Same-version restart execution, scientific convergence,
and measured resource performance remain pending.

Active conductivity adds a schema 13 envelope around the EMPIC particle
and wall policies. The embedded material checkpoint replays the latest
physical midpoint solve, including both charge components and the
last particle and Joule work. After regridding it retains that physical
checkpoint and the ordered meshes since the step. Restore redeposits the
physical source, replays the material projection and weighted Gauss
correction, and checks the resulting fields, charge and mesh work before
publishing. Explicitly zero conductivity follows the existing checkpoint
formats.

Fixed-topology strict-wall records retain schema 1. Fixed-topology specular
records use schema 2 and also store the contact budget and completed-step
event groups. Restore checks
the ordered faces, repeated-flight intervals, and ending position implied
by those records. Each schema restores into its matching particle policy.

Schema 3 stores the mesh receipt and can rebuild the saved current hierarchy
in a destination with different refinements over the same base and domain.
It validates the rebuilt field configuration, the regridded endpoint charge,
the original clock, and the last mesh-work receipt before publication.
Restart preserves earlier physical-step receipts and resumes on the saved mesh.

The restitution policy uses schema 4, including after regridding. It stores
the wall coefficients, the grouped contacts with exact incoming normals,
and the mesh ledger. Restore requires these same coefficients and contact
budget. It checks the incident directions, represented starting state of
each contacted axis, alternate-face flight times, and ending particle
positions before publication. A stored regrid permits rebuilding the saved
hierarchy in a destination with different refinements.

Schema 6 owns thermal-wall checkpoints, whether the latest step was
grouped or the mesh was regridded. Restore matches the wall temperatures,
seed, contact budget, Julia runtime and platform. It reconstructs each
recorded flight through the exact contact groups, redraws the keyed
samples, checks the represented endpoints and recomputes the saved signed
heat and impulse before publication. Grouped reports also replay each
inner wall record. The event stream uses the restored inner step, so
there is no mutable random generator to advance during restore.

Schema 8 uses the same thermal event layout and also binds the represented
tangential velocities. Restore recomputes the energy split and replays the
shifted velocity on every contact before accepting the saved state.

Schema 7 stores the capture policy, exact collector surface sites and
their nodal projection, signed population and face receipts, and latest
contact records. It also stores the accepted inner histories when a
step was grouped. Restore checks first-contact geometry and ordering,
population inventory, surface projection on the saved mesh and exact
total charge before publication.

Schema 11 stores the open collector and emission inventories, issued IDs
and latest prescribed opening rows. Restore replays the opening geometry,
checks represented survivor endpoints at the last inner interval and
matches each terminal flight to its same-interval capture. Its receiving
faces, exact site, velocity, logical slot and stable ID must agree. The
stored counts, signed charge ledgers and projected net cochain must agree
before restoring the physical state.

Schema 12 adds the thermal source configuration and RNG runtime, exact
per-source schedule, and ordered opening records for the latest accepted
inner intervals. Raw and archive restore replay the latest keyed samples,
validate the saved carry and the live or captured IDs, and continue from
the same completed step. Existing schema 9 and 10 records remain readable
with their interior opening rules. Schema 14 binds profiled flux knots
and retains the exact latest inner opening window, both cumulative counts
and carry for each source. Restore recomputes that schedule and replays
the opening trace for every inner interval of the latest accepted call.
Schema 15 records the exact physical bounds of any restricted source patch
and uses the same opening-window receipt for scalar and profiled sources.
Restore reconstructs the area and interior rounding from those bounds and
replays the original keyed positions and velocities. A reservoir that uses
only full-face sources keeps schema 12 for scalar flux or 14 for profiled
flux, including explicit full-face bounds. A source with profiled
`temperature` uses schema 16, including when its flux is profiled or its
position is restricted to a patch. The schema binds the thermal knots
and verifies the latest evaluated temperatures and every retained keyed
birth. Schema 17 binds a profiled drift and the latest exact drift samples,
including when flux or temperature is profiled. Active conductivity keeps
the schema 13 envelope around the particle and source state. Regridding
preserves the source clock, patch geometry, thermal profiles, birth
ordinals and keyed samples. It
redeposits the net collector charge on the new mesh.

Schema 18 stores independent stationary wall laws, the shared diffuse
seed and RNG runtime when applicable, and the signed mixed-face ledger.
Restore replays each retained contact group, the resulting exact and
represented velocities, the wrapped or closed endpoints and grouped
receipts before publishing. The same checkpoint supports regridding
and the existing Ohmic envelope. For a simultaneous restitution and
diffuse contact check in a unit box, start the drift at
`(1/4,1/4,1/2)` with velocity `(-4,-4,0)`. The x and y lower faces are
reached together at `1/16`. If the x coefficient is `1/2`, its normal
departs at `2` and gives the x face exactly `6M` of heat, for weighted
marker mass `M`. The y face supplies the diffuse normal and the free z
sample. Also qualify a specular–diffuse edge, resting passive faces,
two diffuse faces with different tangential temperatures, repeated
contacts, exhausted face budgets and mutated wall-law replay.

The model uses classical particle kinematics and admits mobile species
and zero-weight tracers. Runtime qualification of thermal sampling,
mixed-axis capture and work, tangential drift and Galilean heat transfer,
grouped retry, capture across refinement, and raw and archive continuation
remains open. Thermal inflow also needs independent face-position and
velocity statistics, grouped and single-step history comparisons, opposing
and adjacent opening contacts, tied receivers, periodic wraps, and late
rollback. For profiled temperature, check knots, interpolation at
openings, held endpoints, and rejection of changed profile data on restart.
For profiled drift, check both tangential signs, a zero crossing, unchanged
normal samples and source quotas, and a grouped raw or archive replay.
Restricted patches also need independent
area/count and position checks with mixed source types, a periodic tangent,
a narrow representable interval, regrid, and changed-bound rejection.
Profiled inflow also needs nonunit-area integration controls, multi-knot
and terminal-knot steps, mixed profiles
and scalars, late grouped capacity rejection, and continuation through
regrid with and without active conductivity. Moving PEC geometry,
state-dependent emission laws, local time-level stepping, relativistic pushing, and accelerator and
distributed backends remain open. Ohmic coupling still needs independent
damping, particle-current and Joule separation, material-charge projection,
rollback and restart qualification.
