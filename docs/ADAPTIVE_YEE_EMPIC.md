# Adaptive Yee electromagnetic particle in cell

`AdaptiveYeeEMPIC` couples CPU Float32 or Float64, 3D3V nonrelativistic
particles to electromagnetic fields on an
[adaptive Yee topology](ADAPTIVE_YEE_TOPOLOGY.md). The model owns particle
positions, velocities, weights, species charge and mass, IDs and tags,
electric edge integrals, magnetic face fluxes and extensive nodal charge.
The constructor copies the input particles, and
`adaptive_yee_particles(model)` returns detached snapshots.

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

Full constructor:

```julia
AdaptiveYeeEMPIC(coupling, species; c=1, background_density=0,
                 permittivity=nothing, permeability=nothing, conductivity=nothing,
                 electric=nothing, magnetic=nothing, particle_boundary=:reject,
                 max_wall_contacts=4096, normal_restitution=((1, 1), (1, 1), (1, 1)),
                 wall_temperature=nothing, wall_seed=nothing, wall_velocity=nothing,
                 thermal_inflow=nothing, wall_laws=nothing, collector_faces=nothing,
                 multirate_dt=nothing, max_multirate_substeps=1024)
```

By default the initial electric field solves bulk Gauss for the particle
charge. A supplied `electric` must satisfy the same bulk rows, and a
supplied `magnetic` must have zero normal flux on PEC faces. A uniform
`background_density` integrates against the nodal shape and enters charge
balance without carrying current. A fully periodic topology requires exact
total neutrality.

## Fixed permittivity and permeability

`permittivity` and `permeability` set positive, nondispersive relative
coefficients. Each accepts a scalar, a Cartesian diagonal triple `(x, y, z)`,
or a vector of either in canonical leaf order. The default is one.
Equal-component triples reduce to scalars.

```julia
mu_r = [lower[1] >= 1//3 ? 2 : 1 for lower in mesh.lower]
model = AdaptiveYeeEMPIC(coupling, [ions, electrons];
                         permittivity=3//2, permeability=mu_r)
```

If any leaf has unequal diagonal components, both field forms integrate
the same affine Whitney E and Raviart–Thomas B fields that the particles
gather. This anisotropic mode requires zero conductivity and stores its
fields with nested Maxwell checkpoint schema 3.

Bulk Gauss uses the permittivity-weighted Hodge, and Ampère uses the
reciprocal-permeability Hodge. Faraday and the magnetic divergence act on
the B flux. The particle gather evaluates physical E and B from the
cochains, so the Lorentz force is the same on both sides of an interface.
`electric_energy`, `magnetic_energy`, `modified_energy`, `mesh_work` and
`maxwell_cfl(model)` all use the configured coefficients. Diagnostics
include the `constitutive` profiles when either differs from one. The
profiles are fixed in time.

## Ohmic material

For isotropic media, `conductivity` takes a finite nonnegative scalar or
leaf vector. It weights the electric Hodge blocks independently of
permittivity.

```julia
sigma = [lower[1] >= 1//3 ? 1//8 : 0 for lower in mesh.lower]
model = AdaptiveYeeEMPIC(coupling, [ions, electrons];
                         permittivity=3//2, permeability=mu_r, conductivity=sigma)
```

The Ampère solve adds the Ohmic impulse at the midpoint electric field to
the particle Whitney current. Its nodal divergence updates a separately
stored `material_charge`, which starts at zero and stays neutral in total.
Particle, background and collector charge form `prescribed_charge`. The
reported `charge` and bulk Gauss use the sum of the two.

`last_current_work` is the total current work. `last_particle_current_work`
and `last_joule_work` split it, and Joule work is nonnegative.
`last_modified_total_energy_defect` includes the Joule loss, while
`last_modified_total_energy_defect_after_joule` removes it. Grouped steps
also report `subcycle_joule_work`, `subcycle_joule_work_by_interval` and
`subcycle_particle_current_work`. A failure late in the step leaves both
charge components at the previous synchronized state.

## Synchronized regridding

`regrid!(model, mesh)` accepts a balanced 3D hierarchy with the same base
counts, domain, precision and boundary mask. Particles stay where they
are. The new mesh redraws the background and redeposits the particles.

Refined leaves inherit permittivity, permeability and conductivity. A
coarsened leaf may cover several old leaves only when their coefficients
agree exactly; a mesh that would merge distinct materials is rejected. An
equal hierarchy returns without work.

The transfer integrates the old tangential Whitney E on the new edges and
the old normal Raviart–Thomas B over the new face tiles, using exact
tetrahedron intersections. It checks the new curl against a transfer of
the old curl, then applies an exact nodal-gradient correction so the new
field satisfies bulk Gauss without changing that curl. With conductivity,
the material charge transfers separately and stays in its original bulk
or PEC stratum.

For single-rate stepping, the clock, the fixed step and the last step's
work and wall records survive. The fixed step must still fit the new field
bound. Multirate stepping keeps the macro interval and checks every new
level's cadence. Failure leaves
the original mesh and fields intact. Diagnostics report `regrid_count`,
cumulative signed `mesh_work`, and `last_regrid`, which gives the field
energy before the change, after transfer, after Gauss correction and after
rounding. Particle kinetic energy does not change.

## Select the hierarchy from the fields

```julia
adapt!(model; refine_threshold=0.05, coarsen_threshold=0.01,
       max_level=2, buffer=1, max_leaves=2048)
```

`adapt!` scores each leaf by field oscillation. It takes the exact
component ranges of Whitney E and speed-scaled Raviart–Thomas B at the
vertices of the leaf's fan tetrahedra, combined with those of its face
neighbors (including across periodic seams). The score is the largest of
the six component ranges, in normalized electric-field units.

Complete sibling families coarsen when their combined score is at or
below `coarsen_threshold`. Leaves above `refine_threshold` refine up to
`max_level`, followed by a `buffer` of same-level neighbors (wrapping on
periodic axes) and 2:1 balance across faces, edges and corners. The
result must fit `max_leaves`, counting the base leaves plus seven per
refinement. Thresholds are nonnegative and `coarsen_threshold <
refine_threshold`, except that both may be zero. `buffer` defaults to 0
and `max_leaves` to `typemax(Int)`.

The new hierarchy goes through `regrid!`. The call is rejected if the
fixed step does not fit the new field bound, if materials would merge, or
if a budget is exceeded. An unchanged proposal leaves the regrid ledger
untouched.

## Coupled step

`step!(model, dt; substeps=1, emissions=nothing)` advances one step:

1. Boris half-kick with the old fields.
2. Straight drift at the half-step velocity, keeping periodic winding.
3. Deposit the Whitney current and both endpoint charges.
4. Ampère and Faraday update driven by that current.
5. Closing Boris half-kick with the new endpoint fields.

Particles, fields, charge and diagnostics publish together after all
checks pass. The magnetic gather uses the Raviart–Thomas shape on the same
face fans as the Whitney electric gather, so it reproduces constant
fields, and particle electric work pairs with the same current that enters
Ampère's law.

The default `particle_boundary=:reject` requires particle endpoints to stay
strictly inside on PEC axes; any wall encounter rejects the step. The
first positive step fixes the step size for later steps. Diagnostics
separate current work, field publication roundoff and particle kinetic
change, and combine them into a modified total-energy defect.

## Global coupled substeps

`step!(model, n*h; substeps=n)` advances all leaves and particles through
`n` equal inner intervals. The duration must divide exactly into a
positive representable `h` below `maxwell_cfl(model)`. After the first
step, `h` must equal the stored interval; `n` may change between calls.

Each interval recomputes the Boris kicks, flight, charge, current and
Maxwell update from the previous candidate. The contact budget applies per
interval. Only the final state publishes, and a failure in any interval
leaves the previous synchronized state intact.

The step counter counts inner intervals. Standard diagnostics describe
the last interval. `last_subcycle` gives the batch start time, duration
and count under `field`, initial and final field and kinetic energies, and
per-interval work and wall events under `inner`.

All leaves share one interval. Per-leaf time steps and regridding inside a
batch are not supported.

## Dyadic Maxwell evolution with fine-clock particles

Set `multirate_dt` to a fixed positive macro duration and call
`step!(model, multirate_dt)`. The hierarchy determines the fastest interval as
the macro duration divided by two to the power of the level span. It must
divide exactly in field precision and lie below `maxwell_cfl(model)`. Each
magnetic Hodge band also checks its own interval bound. The optional
`max_multirate_substeps` caps the number of fine intervals.

Every particle advances on the finest clock. Each interval gathers its
opening electric and magnetic field for the first Boris half-kick, drifts
and deposits its own Whitney current and endpoint charges. The field takes
half that integrated current in each of two displacement kicks. Between
them it applies the magnetic Hodge kicks due on each level and one common
Faraday drift. The closing Boris half-kick gathers the resulting electric
and magnetic fields. Internal fine boundaries share the exact field candidate,
and the final half-kick uses the represented macro endpoint that the next
step sees. For zero current this field schedule implements the same
[dyadic vacuum split](ADAPTIVE_MAXWELL_VACUUM.md#level-dependent-time-stepping).

Each fine path checks exact nodal continuity, and each field interval checks
the corresponding bulk electric Gauss change and magnetic divergence.
Fields round once at the macro boundary. Charge, fields, particles and work
publish together only after every fine interval succeeds. A zero-duration
call validates the current state and leaves its history intact.

Diagnostics report macro `step`, `finest_step`, `finest_dt`, level interval
counts, and `last_intervals` with the signed current work and particle kinetic
change for every fine interval. The field accounts each half-current kick
using the electric field averaged across that kick. The exact particle
kinetic change may differ from current work. `particle_work_defect`,
`last_splitting_work` and `last_roundoff_work` sum to
`last_total_energy_defect` for the physical field and particle energies.

This mode requires zero conductivity. Periodic flight
and the `:reject`, `:specular`, `:restitution`, `:thermal` and `:mixed` particle
boundaries use the same finest clock. The actual reflected legs deposit
the interval's Whitney current. A contact at the final endpoint
reflects before the closing Boris kick. At an opening endpoint an outward
flight can create a new contact at that interval's time zero. Simultaneous
face contacts remain grouped. The `max_wall_contacts` face budget applies to
each fine interval, including contacts by zero-weight markers.

Reflecting diagnostics add `last_wall_intervals` with the contact history
and exact wall receipt for each fine interval. `wall_impulse` is the signed
normal impulse delivered to the wall. `wall_work_by_face` is the signed
change in particle kinetic energy due to the material, zero for specular
reflection and nonpositive for stationary passive restitution. Both use lower/upper
pairs in axis order. Restitution's terminal velocity rounding is reported
separately. The after-wall defects remove both contributions.

Thermal and mixed contacts also report the full vector impulse for each
face and its signed heat and mechanical energy exchange. A thermal wall's
prescribed tangential velocity can do mechanical work. In a mixed contact
each face owns its normal exchange. Diffuse faces share the free tangent
exchange when present. Otherwise rough faces share it according to their
slip coefficients. The draw address uses the wall seed, global fine step, population,
particle row and ID, and that particle's contact ordinal within the fine
interval. A rejected macro leaves the fine clock and accepted contact
history unchanged.

### Changing the multirate hierarchy

Call `regrid!` or `adapt!` at a completed macro boundary. The new mesh
keeps the same macro duration. Its level span determines the new fine
interval. The full schedule must satisfy the configured substep cap,
representability and all level stability bounds. A rejected proposal
leaves the old cadence and history in place.

Transfer preserves particle positions, weights, velocities and IDs. It
redeposits the background and live charges, integrates the fields and
corrects bulk Gauss before storage. The mesh work is the change in physical
field energy, including the transfer, Gauss correction and storage rounding.
The cumulative balance is

```text
field_energy = initial_field_energy + total_splitting_work
             + total_roundoff_work - total_current_work + mesh_work
```

The displayed time, macro count and finest-step counter span all meshes.
Wall draws keep using the cumulative finest-step counter even when the
fine cadence changes. After a transfer, `steps_since_regrid` starts at
zero. Latest-interval work and wall diagnostics start empty on the new
mesh. `last_regrid` reports the transfer clock, new cadence and four
field energies. Checkpoints keep the preceding physical step for replay.

Capture, emission and extra global substeps use the single-rate method.
Interface transmission, energy convergence and whole-step cost still
require qualification.

## Specular PEC particle contacts

`particle_boundary=:specular` reflects particles on conducting faces,
including repeated contacts within one drift. Each PEC axis unfolds
independently; equal contact times are grouped and all incident normal
components reverse together. A contact at the end of the drift reflects
before the closing half-kick. The reflected legs deposit through the
Whitney current, so no charge passes through the conductor.

`max_wall_contacts=4096` bounds the incident PEC faces per step, including
zero-weight particles; a corner counts each face. Exhausting the budget
rejects the step. Diagnostics report grouped `wall_events`, the face count
and `wall_impulse` (signed normal reaction, lower/upper per axis).
Specular wall work is exactly zero.

## Passive PEC particle restitution

`particle_boundary=:restitution` with `normal_restitution` gives lower and
upper coefficients `ε` per axis, for example
`normal_restitution=((1//2, 3//4), (1, 1), (1, 1))`. Coefficients lie in
`[0, 1]`, default to one, and must be one on periodic axes.

A contact maps the incident normal velocity `v⁻` to `v⁺ = -εv⁻`;
tangential velocity is unchanged. `ε = 0` stops motion along that axis for
the rest of the drift. The same face budget and current rules as
`:specular` apply.

Per contact the wall receives impulse `mW(v⁻ - v⁺)` and does work
`mW(v⁺² - v⁻²)/2` on the particle (`mW` is the macroparticle mass), summed
as `wall_work`. Rounding of the outgoing velocity is reported as
`wall_velocity_roundoff_work`. `particle_work_defect_after_wall` removes
both from the kinetic change before comparing with current work.

## Diffuse thermal PEC particle contacts

`particle_boundary=:thermal` needs a nonnegative integer `wall_seed` and
`wall_temperature`: per axis a `(lower, upper)` pair, each a Cartesian
thermal-energy triple `(kBTx, kBTy, kBTz)`. PEC faces need positive finite
values; periodic faces use zeros.

```julia
unused = ((0, 0, 0), (0, 0, 0))
y_walls = ((1//4, 1//4, 1//4), (1//5, 2//5, 1//5))
model = AdaptiveYeeEMPIC(coupling, [ions, electrons];
                         particle_boundary=:thermal,
                         wall_temperature=(unused, y_walls, unused),
                         wall_seed=17)
```

At the first outward contact, all PEC faces containing the contact point
are resolved together. Each contacted normal draws an inward Rayleigh
speed with scale `sqrt(kBT_normal/m)` (the flux-weighted Maxwellian).
Each free component draws a centered Gaussian with variance equal to its
mean temperature over the touched faces divided by the mass. The sample
drives the rest of the flight and its current. An outgoing normal that
rounds to zero, or an exhausted contact budget, rejects the step.

Samples come from a stream keyed by seed, inner step, population, particle
position and ID, and group ordinal, so a retried step reproduces them on
the same Julia runtime and platform.

The wall receives vector impulse `mW(v_in - v_out)` and heat
`mW(|v_in|² - |v_out|²)/2`, which may have either sign.
`wall_vector_impulse` and `wall_heat_by_face` report them per face;
constrained components go to their own face and free components are
shared equally among touched faces. `wall_heat` sums the faces and equals
`-wall_work`. Grouped steps report `subcycle_thermal_wall`.

## Tangential motion of thermal material

With `:thermal`, the optional `wall_velocity` gives each face a Cartesian
velocity in the same order as `wall_temperature`. Only tangential
components may be nonzero, and periodic faces must be zero. The PEC planes
do not move, and an all-zero profile is the stationary policy. For example,
`wall_velocity=(unused, ((1//4, 0, 0), (-1//4, 0, 0)), unused)` gives the
two y walls opposite x velocities.

Each free sampled component is shifted by the mean wall velocity of the
touched faces. Each face's mechanical energy gain is its velocity dotted
with its assigned impulse, reported in `wall_mechanical_energy_by_face`
and `wall_mechanical_energy`; the heat fields hold the remainder, so
`wall_work == -(wall_heat + wall_mechanical_energy)`.

## Independent PEC face laws

`particle_boundary=:mixed` takes `wall_laws` as lower/upper entries per
axis. Periodic faces use `nothing`. A PEC face takes `:specular`,
`(law=:restitution, coefficient=e)` with `0 ≤ e ≤ 1`, optionally with a
`tangential` coefficient,
`(law=:thermal, temperature=(Tx, Ty, Tz))` or
`(law=:sheath, wall_potential=V, temperature=(Tx, Ty, Tz))`.
Set `wall_seed` for thermal and sheath faces.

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

A sheath represents a prescribed potential jump from plasma edge to wall.
For each incident normal, `m*v_n²/2 ≤ qV` gives an elastic turn. Above the
barrier the same marker returns with inward normal energy
`max(qV,0) - T_n*log(U)` for an open uniform draw `U`. This samples the
escaping flux for either sign of the potential. The two crossings have
opposite charge and cancel the static potential work. The PEC field solve
has no separate sheath layer.

At an edge or corner every touched normal stays constrained. A turning
sheath exchanges normal impulse only. A resting or departing particle has
no new sheath impact on that axis. Each thermal or transmitting face draws
its own inward normal. Free components draw from a Gaussian at the mean
temperature of these diffuse faces, which divide the tangential work and
impulse equally. Each face uses one contact from the step budget.
Grouped steps report `subcycle_mixed_wall`.

### Tangential restitution and drift

`(law=:restitution, coefficient=e, tangential=r)` sets `0 ≤ r ≤ 1`.
Omitting `tangential` or using one preserves the smooth law. The optional
`wall_velocity` uses the thermal face order above. Nonzero tangential
motion is allowed on rough, diffuse or sheath faces. A reflected sheath
exchanges only normal impulse. A transmitting sheath joins the diffuse
faces, whose mean drift shifts the free Gaussian components.

With no diffuse return, a single rough face maps a free component to
`v′ = u + r(v − u)` for material speed `u`. When several rough faces
arrive together, let `N` be their number and
`a_d = (1 − r_d)/(N (1 + r_d))`. Solve the common midpoint relation
`v′ = ((1 − Σa_d)v + 2Σa_d u_d)/(1 + Σa_d)`. Each face receives impulse
`2 M a_d (v_mid − u_d)` and heat `2 M a_d (v_mid − u_d)²`, with
`v_mid = (v + v′)/2` and marker mass `M`. A smooth face leaves free
tangents alone. Every touched PEC normal remains constrained.

The diagnostic checks the summed impulse of each component. Mechanical
energy is the dot product of each velocity with its face impulse, and
`wall_work = -(wall_heat + wall_mechanical_energy)` for moving material.
The reflected path uses exact velocities up to the terminal store.
`wall_velocity_roundoff_work` measures that last rounding.

## Absorbing PEC particle contacts

`particle_boundary=:capture` removes particles at conducting walls and
needs at least one PEC axis. After the first half-kick, the drift ends at
the first exact PEC intersection (including one at the end of the
interval), and the captured marker gets no closing kick. Each incident
face counts toward `max_wall_contacts`.

The path deposits the usual Whitney current, and its final nodal shape
stays on the wall as fixed collector charge. Total source charge is
background plus surviving particles plus collector. The collected charge
is reported separately from the field's boundary displacement charge.

Each impact keeps its location, time, slot, ID, tag, weight and incident
velocity. The collector receives the charge, momentum and kinetic energy,
split equally among touched faces, reported under `collected`.
`wall_work` is minus the incident kinetic energy. Grouped steps report
`subcycle_capture`. Regridding redeposits the collector charge on the new
PEC vertices at the same physical sites.

### Select collecting faces

With `:capture` or `:open`, `collector_faces=((xlo,xhi),(ylo,yhi),(zlo,zhi))`
selects which PEC faces collect; periodic entries must be `false`. A
particle that reaches an unselected face rejects the step, and at an edge
or corner every reached face must be selected. Emission may use any PEC
face. The default collects on all PEC faces.

## Prescribed particle emission

`particle_boundary=:open` keeps the capture law and enables
`step!(model, dt; emissions)`. Each row names an existing population, a
position on a PEC face, an inward velocity, a positive weight and an
optional tag. Initial IDs must be positive and unique; new IDs are issued
in input order above the initial maximum.

```julia
model = AdaptiveYeeEMPIC(coupling, [ions, electrons]; particle_boundary=:open)
launch = (
    (population=2, position=(0.0, 0.25, 0.375),
     velocity=(0.25, -0.125, 0.0), weight=0.01, tag=3),
)
step!(model, dt; emissions=launch)
```

This example assumes a conducting x axis. At an edge or corner the
velocity must point inward on every touching face. The newborn drifts to
its first PEC contact or the end of the interval; a survivor gets the
closing half-kick, and a captured newborn keeps its ID in the capture
records. In a grouped step only the first interval receives emissions.

At launch the collector loses exactly the nodal charge the particle gains,
so no edge current appears at the wall. The collector stores net capture
minus emission. `emitted` reports launch momentum and energy per face, the
latest source records and cumulative charge and count. `wall_work` is
launch kinetic energy minus captured kinetic energy, and grouped steps
report `subcycle_wall_work`.

## Kinetic thermal inflow

An `:open` model can also inject particles from a thermal reservoir:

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

`thermal_inflow` takes `seed`, `sources` and optional `max_births`
(per inner interval, default 4096). Each source has:

| Field | Meaning |
|---|---|
| `population`, `axis`, `side` | Target species; a nonperiodic axis; `:lower` or `:upper`. |
| `flux` | Marker weight per unit face area per unit time. A positive scalar, or a piecewise-linear profile `(times=(0, 1//4, 3//4), values=(0, 1//8, 0))` that is zero outside its knots. |
| `weight` | Positive marker weight. |
| `temperature` | Positive thermal-energy triple, or a profile `(times=(0, 1), values=((1, 2, 2), (2, 3, 4)))`. |
| `drift` | Optional tangential mean velocity pair (default zero), or a profile of pairs. |
| `patch` | Optional `((a_lo,a_hi),(b_lo,b_hi))` over the two tangent axes in increasing order; default is the full face. |
| `capacity` | Optional nonnegative integer stock of markers for this source. Omit it or use `nothing` for an unlimited source. |
| `tag` | Optional, default 0. |

Profiles need at least two strictly increasing nonnegative times. The
temperature and drift profiles are evaluated at each inner opening time
`(k-1)*h` and held at their end values outside the knots. Each patch
interval must lie in the face and contain at least one interior grid
coordinate.

The normal speed follows the flux-weighted half-Maxwellian; tangential
components are centered Gaussians plus the drift. With `F(t)` the exact
time integral of flux, the cumulative count per source after inner step
`k` is `floor(area * F(k*h) / weight)`; the increment launches as one
cohort at the opening of interval `k`, and the fractional remainder
carries forward. Explicit `emissions` launch first, then sources in
configuration order. Draws do not depend on mesh refinement, threading or
the number of prescribed births.

Thermal newborns follow the same first-flight capture, current and
closing-kick rules as prescribed ones and share the contact budget. A
failure in a late inner interval rolls back the whole call, including IDs
and carry. The `thermal_inflow` diagnostic reports per-source counts,
carry and the latest opening records.

### Finite thermal stock

Give each emitting face or patch its own finite supply with `capacity`.
This example uses a mesh with conducting x and y axes.

```julia
thermal = (
    seed = 42,
    max_births = 64,
    sources = (
        (population=1, axis=1, side=:lower, flux=1//8, weight=0.01,
         temperature=(0.02, 0.02, 0.01), capacity=500),
        (population=2, axis=2, side=:upper, flux=1//4, weight=0.01,
         temperature=(0.01, 0.02, 0.02), capacity=250),
    ),
)
model = AdaptiveYeeEMPIC(coupling, [ions, electrons];
                         particle_boundary=:open, thermal_inflow=thermal)
```

Each source caps its cumulative whole-marker demand from the area
integral at its stock. The last cohort can use less than the demanded
amount. Fractional carry and draws stop when the stock empties. A
zero-capacity source never launches. Several sources can launch in the
same interval, sharing the combined birth and contact budgets. Samples
start inside their own face or patch. A newborn that reaches multiple
collecting faces at an edge or corner deposits its flight current and
shares the material arrival receipt as in the unlimited model.

When any source sets a capacity, scheduled sources own all births.
They can include an unlimited source on a separate schedule. Collected
particles do not refill these stocks, and stock counts bound particle
supply independently of the thermal energy prescribed at launch. The
`thermal_inflow.stock` diagnostic reports used and remaining marker
counts and weights by source, plus the last inner interval's births.
The existing emission ledger reports momentum, charge and energy
transferred at the faces.

## Checkpoints and restart

`save_checkpoint`, `load_checkpoint!`, `archive_run` and `load_archive!`
store and restore the synchronized fields, particles, clock, work receipts
and background. Restore checks the base, domain, boundary mask, speed,
precision, background and constitutive profiles, recomputes nodal charge,
and replays the latest step's wall and source records before publishing.
Restores that replay random samples (thermal walls, mixed walls with a
thermal or sheath face, thermal inflow) require the same configuration, seed, Julia
runtime and platform.

The nested Maxwell policy fixes the [particle shapes and field mass
matrix](ADAPTIVE_YEE_TOPOLOGY.md#geometry-and-restart). For historical
geometry, construct the target from `AdaptiveYeeCoupling(mesh; legacy_numbering=true)`.

The schema is chosen from the configuration; the first matching row wins.

| Schema | Used when |
|---|---|
| 25 | Multirate stepping after one or more mesh changes |
| 28 | Multirate mixed faces with tangential restitution or material motion |
| 27 | Synchronized mixed faces with tangential restitution or material motion |
| 24 | `multirate_dt` with at least one sheath face |
| 23 | Synchronized `:mixed` with at least one sheath face |
| 22 | `multirate_dt` with `:thermal` or `:mixed` without sheaths |
| 21 | `multirate_dt` with `:specular` or `:restitution` |
| 20 | `multirate_dt` with `:reject` |
| 19 | `collector_faces` is set (wraps the state below) |
| 13 | Nonzero `conductivity` (wraps the state below) |
| 18 | `:mixed` without sheaths |
| 26 | Thermal inflow with at least one finite `capacity` |
| 17 | Thermal inflow with a profiled `drift` |
| 16 | Thermal inflow with a profiled `temperature` |
| 15 | Thermal inflow with a `patch` |
| 14 | Thermal inflow with a profiled `flux` |
| 12 | Thermal inflow, scalar flux, full face |
| 11 | `:open` without thermal inflow |
| 8 | `:thermal` with a nonzero `wall_velocity` |
| 7 | `:capture` |
| 6 | `:thermal` |
| 5 | Last step was grouped (`:reject`, `:specular`, `:restitution`) |
| 4 | `:restitution` |
| 3 | After a regrid (`:reject`, `:specular`) |
| 2 | `:specular` |
| 1 | `:reject` |

Restore also accepts schema 9 for plain open boundaries and schema 10 for
scalar, full-face thermal inflow. Those schemas use the earlier mover and
require emission history without a terminal first-flight capture. Current
writers use schemas 11 and 12 for those configurations.

Schema 26 binds each source's capacity, exact remaining inventory and
per-face charge transfer. It replays the latest deterministic cohorts
including empty or depleted intervals. Regridding leaves the physical
source areas and stock counts intact. The existing collector selection
and Ohmic wrappers can contain this state.

Schema 20 binds the configured fixed hierarchy, material coefficients and
dyadic clock. It stores the latest macro opening fields and particles.
Restore recomputes every fine trajectory, current and magnetic Hodge
interval, and checks final fields, particle records, charge, and individual
work receipts before publication. The raw and archive routes use the same
replay.

For all reflecting schemas, both the opening and final populations may
lie on a PEC face. Periodic coordinates must stay in the half-open box.
Reflecting schema 21 also binds the face budget, boundary policy and exact
restitution coefficients. Its replay compares the grouped contacts at each
fine interval and the exact directional wall work and impulse before
publishing.

Schema 22 binds the diffuse temperatures, tangential wall velocities or
mixed face laws, and the seed and Julia runtime provenance when the wall
uses random draws. Replay regenerates every outgoing wall sample and
compares each fine interval's grouped events and exact impulse, heat,
mechanical work and rounding receipts.

Schema 24 adds the signed sheath potential and replays the turn or diffuse
return of each incident marker. Schemas 27 and 28 also bind tangential
restitution and any material motion, including their effect on subsequent
contacts. Schema 25 wraps the configured multirate
state after a mesh change. Restore into the original mesh and material
configuration. The reader checks the complete cadence history, replays
the last physical macro preceding the latest consecutive transfers when
present, repeats those transfers, and replays the latest macro on the
active mesh when present. It checks the global clock, unchanged particle
inventory and cumulative field and mesh work before publication. It
retains earlier transfer receipts without storing every old field array.

Single-rate mesh records allow a destination with different refinements
to rebuild the saved hierarchy on the same base and domain.

## Scope and limits

- CPU, Float32/Float64, classical (nonrelativistic) particles.
- Fixed in time: material profiles, PEC geometry (no moving walls), wall
  laws and emission laws.
- One shared particle clock. Multirate magnetic kicks use level intervals.
- No accelerator or distributed backend.

## Tests

- [`adaptive_yee_empic.jl`](../test/models/adaptive_yee_empic.jl): orbits in
  uniform fields, charge and current in each kind of medium, reversed motion,
  groups of steps, new meshes and the adaptation.
- [`adaptive_yee_empic_walls.jl`](../test/models/adaptive_yee_empic_walls.jl):
  exact bounce paths, rough walls, thermal and sheath emission, also with two
  rates.
- [`adaptive_yee_empic_open.jl`](../test/models/adaptive_yee_empic_open.jl):
  collected particles, prescribed launches and thermal inflow.
- [`adaptive_yee_empic_restart.jl`](../test/models/adaptive_yee_empic_restart.jl):
  every kind of checkpoint, archives and files of the versions 9 and 10.

F22 in [the support matrix](OPENCODE_SUPPORT_MATRIX.md) lists the cases.
