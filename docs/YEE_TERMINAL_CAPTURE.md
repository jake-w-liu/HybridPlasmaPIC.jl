# Particle boundaries in bounded Yee electromagnetics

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
interior drift needs a strictly interior exact and stored endpoint. The
drift is linear, so this excludes a crossing, and the event-free clearance
guard does not apply to capture or open boundaries. The completed Boris kick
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
and both endpoints of the last field-energy balance before publication.
The original event-free schemas 2 and 3 remain available for their matching
configurations.

## Earliest capture during the drift

Set `particle_boundary=:drift_capture` to allow one isolated arrival during
the external drift with the default contact limit.

```julia
state = YeeElectromagneticPIC(grid;
    shape=YeeTriangularCloud(0.0625), particle_boundary=:drift_capture)
init!(state, particles)
step!(state, particles, dt)
capture = yee_electromagnetic_diagnostics(state, particles).drift_capture
```

The opening Boris half-kick sets a represented drift velocity `u`.
The solver finds the earliest exact positive `(wall-x)/uₓ` over the entire
live population through the represented external `dt`. Exact ties reject.
At the selected time, the solver advances the longitudinal electric field with
the live deposited current of the first segment. The arriving particle's entire cloud then
transfers into the plate through the longitudinal death row. Its wall
momentum and kinetic receipts use the incoming drift velocity. All surviving
particles continue over any exact positive remainder and receive the final
Boris half-kick. This order also applies to a hit at the end of the drift.
The terminal policy above retains its own final kick before capture.

The interior split uses exact elapsed time and exact intermediate centers.
Each live segment deposits its longitudinal current. Captured charge
contributes no second live segment. Exact
longitudinal continuity telescopes through the two live segments and the
death impulse with the plate-charge increment. The final stored endpoint
is used for the last live charge deposition.

The transverse fields take one Maxwell step over the whole `dt`, however many
captures divide the drift. Its current sums the complete flights, each with its
own duration. The longitudinal field has no curl in one dimension, so only this
field may change in between. Dividing the step of the waves would amplify them:
leapfrog bounds the wave energy only while its steps have one length, and
captures cut it at random times. With the four captures per step of the
[open plasma run](../benchmark/open_yee_plasma.jl), the energy of the shortest
waves grew at the rate 0.01 in units of the plasma frequency.

Every live segment contributes its own longitudinal work bracket, and the
transverse work has one bracket for the drift. The wall still
uses the same signed passive receipt `K+Wdeath`. The optional conductive
layer keeps its two outer damping stages and per-face loss measurement.
The external clock retains its fixed represented `dt` and advances once.
The entire transaction rejects if a survivor would hit a second wall within
the same external drift, the later stage cannot be represented, or an
energy or admissibility check fails. Ordinary particle vectors retain their
identities and survivors keep their order.

Checkpoints and archives use schema 5 for this policy. In addition to the
common capture ledger, it stores the incoming start, exact local elapsed
time, both longitudinal work terms and the transverse work. Restore checks the
represented drift reaches its plate at that time and that these terms sum to
the macro receipt.
The elapsed time is relative to the last step.

### Relativistic capture

Set `relativistic=true` with `:terminal_capture` or `:drift_capture`.
The first relativistic Boris half-kick produces a stored subluminal physical
velocity. The crossing time `(x_wall−x₀)/v_x` is then an exact quotient.
Terminal capture requires contact at the end of the external interval. Drift
capture also admits an earlier contact and advances the survivors through
the remainder. A step with multiple exiting particles or a survivor that
rounds onto a plate is rejected. Each live path supplies longitudinal and
transverse cloud current, and the plate transfer uses a separate longitudinal
death row.

The wall gains `w*m*γ*v` and `w*m*c²*(γ−1)+Wdeath`. The solver checks
passivity against the exact Lorentz radical and exact represented death
work. It also requires the represented received energy to be nonnegative.
Kinetic energy and each momentum component are rounded once per captured
particle to grid precision, then accumulated as exact rationals in the
wall ledger. The live physical energy diagnostic rounds the full algebraic
change in particle kinetic plus field energy. That represented change,
the wall receipts and the layer loss close the reported total defect.

With an active transverse layer, the opening kick uses the first-damped
field and the closing kick uses the sourced field before the final damping.
The layer work includes the separate death work. Raw and archive schemas
29 and 30 bind terminal and drift capture respectively. Active layers use
31 and 32. All four replay the latest step from detached opening fields,
particles and plate inventory and check the closing current, fields,
particles and every receipt. These policies use a single-event,
source-free particle map.

### Tied and successive arrivals

Set an explicit per-step budget above one to admit tied and successive
arrivals during the same linear drift.

```julia
state = YeeElectromagneticPIC(grid;
    shape=YeeTriangularCloud(0.0625), particle_boundary=:drift_capture,
    max_drift_captures=8)
init!(state, particles)
step!(state, particles, dt)
capture = yee_electromagnetic_diagnostics(state, particles).drift_capture
```

The first Boris half-kick still determines the drift velocity of each
particle. The solver orders all exact wall times in `(0,dt]` and groups
equal times across both plates. Every positive interval deposits the
longitudinal current of the particles present for that interval, and the waves
take one step with the transverse current of all flights. A group's arriving clouds transfer to their plates together, and
the survivors advance over the remaining time, even if only the field
remains. There is one final Boris half-kick for survivors and one external
clock advance. The last live segment uses each survivor's represented
endpoint. The actual integrated current combines all represented live and
death impulses and rounds the result once for storage.

At a tied time, the simultaneous stationary cloud-to-plate rows are summed
before rounding and applying the longitudinal source row. Each particle's
signed death work is its exact charge times the unit-charge row work for its
plate against the shared electric midpoint. The sum enters the field and
wall budgets, with a separate group defect for the actual represented
field-energy change plus that raw work. Each receipt of a passive wall must
be nonnegative independently. The dying charge contributes no later live
current. Particles that survive the entire step must end their exact and
stored drift strictly inside. Any budget, field, transport or passivity failure
rejects the entire external step.

The `drift_capture.flight` diagnostic records each exact elapsed time,
the ordered arrivals, the live work leading to that group, the face
work coefficients, the group's field-energy change and defect, and its
maximum longitudinal row residual. Restore checks the represented
field-energy change plus signed charge work against the recorded defect. The final live work is stored separately. The
`drift_capture.last` totals give last-step charge, impulse, kinetic energy
and death work by plate. Schema 6 saves these ordered flight records and
requires the same capture budget on restore. Schemas 4 and 5 retain the
single-arrival payload and behavior.

These policies resolve the represented linear drift. Continuous-force
contact certification, sheath coupling to capture, and moving or
external-circuit walls remain open.

## Prescribed opening inflow on the PEC faces

Set `particle_boundary=:open` to supply particles from one or both faces
while keeping the same PEC field boundaries. Each step may receive an
ordered tuple or vector of prescribed inflow rows.

```julia
state = YeeElectromagneticPIC(grid;
    shape=YeeTriangularCloud(0.0625),
    particle_boundary=:open,
    max_drift_captures=8)
init!(state, particles)
source = (
    (population=1, side=:left, weight=0.01, velocity=(0.3, 0.1, 0.0), tag=1),
    (population=1, side=:right, weight=0.01, velocity=(-0.3, 0.0, 0.1), tag=2),
)
step!(state, particles, dt; inflow=source)
inflow = yee_electromagnetic_diagnostics(state, particles).open_boundary
```

Each row addresses an existing mobile species slot and inherits that
population's mass and charge. The weight and all velocity components
are stored in grid precision, with a strictly positive weight and an
inward normal velocity at the selected face. A birth starts at the
exact wall after the first half-kick of the already live particles.
Its prescribed velocity is the drift velocity. By default the new particle
must finish its first live drift strictly inside the domain, both exactly
and after storage rounding, before receiving the common final half-kick.
Set `capture_newborns=true` to allow arrivals at the opposite plate at or
before the end of this drift. Each arrival joins the same chronological
capture groups as incumbent particles, counts toward `max_drift_captures`,
and deposits live current only through its exact flight time. The open
boundary ledger keeps the birth and capture receipts under the same ID.
All injections occur at the opening. This path uses the ordinary nonrelativistic species
mover and the same fixed external timestep and rest bounds, with
the latter also checked against the enlarged population.
For a marker with `abs(vx) <= c`, the explicit Maxwell CFL restricts its
first drift to less than one cell spacing. Opposite-plate capture exercises
the represented open-boundary path in numerical regimes that permit faster
markers relative to the configured field wave speed, such as reduced `c`.

The opening stationary transfer uses the opposite sign of the
cloud-to-plate capture row. For signed macroparticle charge `Q` its
longitudinal impulse is `Q*(A_e(wall)-Bside)`. The free plate loses
`Q`, a complete cloud appears at the wall and the exact Gauss change
is the negative of the stationary impulse. Both faces' rows share one
rounding and electric midpoint. The stationary transfer adds no
transverse current. The subsequent moving clouds contribute their
own longitudinal and transverse impulses on every live interval.
The stored total impulse rounds their sum together with the
represented opening and capture impulses.

Each birth has kinetic energy `K_birth`, impulse `m*w*v`, and signed
electric field work `W_birth` from its stationary row and the common
midpoint. The reservoir supplies `K_birth-W_birth` and `m*w*v`.
Its recorded energy and momentum gains are the negatives of these
terms, plus the signed receipts from the particles captured by that
plate. Positive work transfers energy from the field. The layer keeps
both outer damping brackets, and live work, opening work and death
work retain their own electric endpoints. For field loss `D` from the
layer and total live-domain energy change `Δ(K+U)`, the total defect is

```text
Δ(K+U) + D + Σ_face (K_capture + W_death + W_birth - K_birth)
```

The energy of an arrival at an open face, `K_capture + W_death`, may be
negative. This happens to a slow particle that the field near the plate
holds back: moving the rest of its cloud into the plate then costs more than
its kinetic energy. The reservoir supplies the difference, and its signed
energy records it. A passive plate rejects the step instead.

The reservoir accounts for the charge and particle recoil of the
prescribed source at the PEC surface. The caller chooses source rows
each step. Omit `inflow` or supply an empty sequence to run that
step without births. The `open_boundary` diagnostic holds the last
birth records and exact work, face-resolved cumulative supplied
quantities, and the cumulative signed reservoir gains. Capture
receipts remain available through the sibling `drift_capture` diagnostic.

Birth IDs increase in input order above the maximum initial ID across
all species. A new ID is consumed only by a successful step. Particle
storage requires ordinary resizable vectors. Incumbent survivors keep
their order and newborns append in source order within each species.
The model stages the source, field and population changes before
publishing the new particles, plates, histories and clock together.

Raw checkpoints and checksummed archives use schema 7. Restore
requires the same open capture budget and layer configuration. The
saved state carries free plates, full endpoint state, prior grouped
captures, the cumulative source inventory and the last ordered opening
rows. It checks the completed newborn endpoints, replays the represented
stationary transfer and derives the signed reservoir work from the
restored records. Subsequent rows are supplied on each call as before.
`capture_newborns=true` uses schema 15 for prescribed and thermal sources.
Restore recomputes the newborn flight times and verifies each absorbing
plate, drift velocity, ID and birth slot against the grouped capture
receipt. Any survivor is verified against its rounded endpoint.

## Scheduled inflow with prescribed launch velocities

Use `scheduled_inflow` on an open boundary to assign independent time-dependent
marker supplies to populations and plates. Each source uses a fixed inward
three-component velocity and a fixed marker weight.

```julia
sources = (
    (population=1, side=:left, weight=0.5, velocity=(0.2, 0.0, 0.05),
     flux=(times=(0.0, 0.02, 0.05), values=(0.0, 120.0, 0.0))),
    (population=2, side=:right, weight=0.25, velocity=(-0.1, 0.04, 0.0),
     flux=(times=(0.03, 0.07), values=(80.0, 80.0)), tag=4),
)
state = YeeElectromagneticPIC(g; shape=YeeTriangularCloud(a),
    particle_boundary=:open, max_drift_captures=8,
    scheduled_inflow=(sources=sources, max_births=128))
init!(state, species)
step!(state, species, dt)
inflow = yee_electromagnetic_diagnostics(state, species).open_boundary
```

Each `flux` gives marker weight per unit time. Supply a positive integer,
rational, Float32 or Float64 constant, or a piecewise-linear time profile
with nonnegative flux and zero exterior support. The source emits the
difference of its cumulative whole-marker counts at the closing and opening
boundaries. Counts use the exact flux integral
divided by marker weight and rounded down. For accepted step `k`, the
integration bounds are `(k - 1)Q(dt)` and `k Q(dt)`, where `Q(dt)` is the exact
value of the stored fixed interval. Fractional weight carries independently
for each source. All births occur at the step opening in source order.

The interval birth cap covers all sources and is checked before any birth
rows are allocated. Births on the same plate share the prescribed-inflow
charge transfer and electric work bracket. The standard first-flight capture
option and transverse conductive layer apply. Configure scheduled inflow or
thermal inflow at construction. The open model also accepts prescribed rows
per step when used without a configured source.

The `scheduled_sources` entry in `open_boundary` reports each channel's last
and cumulative counts and pending weight. Raw and archive schema 18 bind the
ordered rate profiles, launch velocities, weights, tags and birth limit.
Restore recomputes the latest counts and carries and replays the ordered
launch rows against the saved birth, current and capture receipts. The
source uses the step count and fixed interval as its clock.

## Kinetic thermal inflow

An open solver can supply its own opening rows from a prescribed kinetic
reservoir. Pass `thermal_inflow` when constructing the solver and call
`step!(state, particles, dt)` without a prescribed `inflow` keyword.

```julia
thermal = (
    seed=17,
    max_births=128,
    sources=(
        (population=1, side=:left, flux=1//2, weight=1//100,
         temperature=(1//20, 1//20, 1//20), drift=(0.1, 0.0), tag=1),
        (population=1, side=:right, flux=1//4, weight=1//100,
         temperature=(1//16, 1//16, 1//16), tag=2),
    ),
)
state = YeeElectromagneticPIC(grid;
    shape=YeeTriangularCloud(0.0625), particle_boundary=:open,
    max_drift_captures=8, thermal_inflow=thermal)
init!(state, particles)
step!(state, particles, dt)
```

Each source supplies particle weight per unit time. Its `temperature`
specifies Cartesian thermal energies. Optional `drift` sets the tangential
y and z means, and `tag` defaults to zero. A scalar flux is strictly positive
and constant. For a time-dependent source, set
`flux=(times=(0, 1//4, 3//4), values=(0, 1//2, 0))`. The time and value
lists have at least two entries each. Times are nonnegative and strictly
increasing. Values are finite and nonnegative. Integer, rational,
Float32 and Float64 knots retain their exact values. The flux is linear
between consecutive knots and zero before the first and after the last.
The integral reaches its final value at the last knot even when the last
flux value is positive. Scalar and profiled sources can share a reservoir.

Temperature and drift also accept profiles with the same time format.
For example, `temperature=(times=(0, 1), values=((1, 1, 1), (2, 3, 4)))`
sets the Cartesian energies between two knots. Each temperature value
is a triple of positive energies, and each drift value is a pair of
finite tangential velocities. These profiles interpolate exactly at the
step opening and hold their first and last value outside the knot
interval. Only the flux profile determines how many markers are emitted.

Let `F(t)` denote the integral of one source's flux from time zero to `t`.
At completed step `k`, its cumulative count is
`floor(F(k * dt) / weight)`. The computation uses the exact represented
fixed step and marker weight and integrates the original knots. It uses the
step index to define time. For scalar flux this is the same count as
`floor(k * dt * flux / weight)`. The difference between the cumulative
counts at the two step boundaries supplies a single cohort at the step
opening. A quota that crosses a knot within the interval contributes to that
cohort. Individual marker births have no event time inside the interval.
Each source's exact remainder stays below one marker weight.
`max_births` caps the total births in one step and defaults to 4,096.
`open_boundary.thermal_sources` reports cumulative and latest realized
counts and pending weight.

The inward normal speed has the flux-weighted Rayleigh law with scale
`sqrt(temperature[1]/mass)`. Tangential components use independent
Gaussians with the corresponding thermal scales and prescribed means.
Their deterministic streams are keyed by the source order and its
cumulative emission ordinal. The extreme normal samples on the open
uniform grid must finish strictly inside the domain after rounding or
reach the opposite plate when first-drift capture is enabled. Each actual
sample must meet the same geometry and representation checks. Constant
temperatures are admitted at the first step for sources
that can emit a whole marker. Profiled temperatures are admitted at each
opening that emits markers, using that opening's normal energy. A range
or capacity failure leaves the accepted source counts, fields and
particles unchanged.

Thermal births use the existing thickness-aware cloud transfer, path
current, final kick and signed plate and reservoir budgets. Schema 8
binds source order, flux, weights, temperatures, drift, tags, seed, birth
limit and RNG runtime. It verifies the analytically scheduled species
and face inventories, redraws the latest thermal velocities, and then
restores the same field and particle phase as prescribed inflow. For
flux-only profiles, schema 9 binds the exact knots and zero exterior
extension. It also retains the latest opening cohort's exact clock interval,
per-source cumulative counts at both ends and pending weight. Before raw
or archive restore, the loader recomputes that schedule and verifies the
ordinary opening rows and deterministic draws. Schema 14 additionally binds
temperature or drift profiles and replays their exact opening values as
well as the latest cohort. With first-drift capture, schema 15 retains the
source configuration, any profile evidence and the matched birth and
capture receipts. Otherwise constant sources use schema 8 and sources
with only a flux profile use schema 9.

## Stationary specular particle walls

Select `particle_boundary=:specular` on a closed 1D3V PEC grid. The
[transverse conductive layer](#reflecting-walls-with-the-transverse-conductive-layer)
is optional for classical motion. Specular walls keep every marker in its population
and leave the isolated free-plate charges fixed. The fixed external timestep,
Maxwell CFL, rest bounds, and synchronized field and particle phase still
apply.

```julia
state = YeeElectromagneticPIC(grid;
    shape=YeeTriangularCloud(0.0625), particle_boundary=:specular)
init!(state, particles)
step!(state, particles, dt)
wall = yee_electromagnetic_diagnostics(state, particles).specular_wall
```

The opening Boris half-kick sets the drift velocity `u`. Starting at `x`,
a contact with wall coordinate `b` occurs at the exact elapsed time
`(b - x)/uₓ`. The normal velocity changes sign at contact. The remaining
drift travels in the opposite direction with the same transverse velocity.
By default each marker can reflect at most once in the step. A contact
exactly at the closing time, a second contact, or a final center that
rounds onto a plate rejects the complete step.

The incoming and outgoing pieces share the exact wall position and use the
once-rounded interior closing center for deposition. For a marker of charge
`Q=q*w`, the longitudinal impulse on an edge is the sum of signed cumulative
cloud differences on those pieces. The wall contributions cancel exactly,
leaving `Q*(Aₑ(x_close) - Aₑ(x_open))`. Each transverse component integrates
the same nodal cloud over both pieces with their own elapsed times and the
common transverse drift velocity. All contributions to each stored current
entry are summed before rounding. The field advances through one full
Maxwell step, and the final Boris half-kick uses the resulting field and the
reflected drift velocity. Contact times describe this split map.

After the first accepted step, `wall.contacts` gives the latest contacts in
population and marker order, with the particle ID and tag, side, elapsed
time, signed normal momentum given to the wall, and signed position
rounding `x_stored - x_ideal`. The wall receives `2*m*w*uₓ`, negative at
the left wall and positive at the right wall for positive-weight markers.
The stored sign change has zero kinetic-energy defect. `wall.wall_momentum`
and `wall.wall_work` are left/right pairs, with exactly zero work at each
stationary wall. Field source work and physical energy changes retain their
separate diagnostics.

Classical lossless single-contact checkpoints use schema 10. The last accepted
step retains the opening fields, positions, and velocities. During restore
these values reproduce both kicks, the represented current and fields, the
closing particles, the energy histories, and the contact receipt before any
public state changes. Resume using the same specular configuration. Schema 10
stores only the last step's wall receipt.

### Relativistic specular particles

Use `relativistic=true` with `particle_boundary=:specular` and
`max_wall_contacts=1`. For two lossless plates, omit `normal_restitution`
or set both coefficients to one. The optional
[transverse layer](YEE_TRANSVERSE_CONDUCTIVE_PIC.md) applies to each
relativistic reflecting law.
The normal velocity reverses exactly at the stationary plate and
the two tangential velocities stay fixed through the contact. This preserves
`|v|`, `γ` and kinetic energy across the reflection.

The drift uses the first-kicked physical velocities and the reflected current
path above. The Maxwell CFL and `|vx| < c` bound the full drift length by the
grid spacing. A collision exactly at the closing time, or a final center
that rounds onto a plate, rejects the step.

Each contact records the signed `momentum_coefficient = 2*m*w*vx_in` and
`gamma_squared = 1/(1-|v|²/c²)` as exact rationals. Their product after taking
the square root of `gamma_squared` gives the signed wall momentum. The two
plate sums round once to finite grid-precision values. Wall work is exactly
zero and field source work remains separately reported.

Raw and archived checkpoints use schema 20, or 25 with the active layer.
The opening witness replays
the relativistic half-kicks, reflected current, closing field and particle
state, wall receipts and energy histories before publishing the restart.

### Relativistic passive restitution

With the same stationary specular configuration, pass
`normal_restitution=(e_left, e_right)` with each coefficient in `(0,1]`.
In the stationary wall frame the ideal outgoing proper velocity is
`(-e*u_x, u_y, u_z)` for incoming `u = γv`. The smooth plate keeps the
ideal tangential momentum and dissipates kinetic energy. Conversion back
to physical velocity can change both tangential velocity components.

The incoming leg and wall time use the first-kicked physical velocity.
The outgoing leg and its current use the materialized outgoing vector.
The map rounds the physical components to nearest, with magnitude rounding
toward zero when needed to preserve passivity. The represented outgoing
normal velocity must point away from the plate, with a strictly interior
closing center. Both legs share the exact wall coordinate, so their
longitudinal cumulative cloud differences telescope.

For weighted mass `M`, the contact record retains exact rational velocity
components and Lorentz squares. The plate diagnostics report signed vector
momentum `M*(γ_in*v_in - γ_out*v_out)`, ideal heat
`M*c²*(γ_in - γ_ideal)`, and signed velocity-rounding work
`M*c²*(γ_out - γ_ideal)`. The represented wall energy is
`M*c²*(γ_in - γ_out)`. Each plate total rounds once from the algebraic
contact terms. Mechanical wall work is zero for the stationary plate.

Schema 21, or 26 with the active layer, replays both kicks, the represented
outgoing velocity and current, the field and particle endpoint, and the
signed wall transfer under the configured coefficients. The all-lossless
pair uses the corresponding lossless schema.


### Relativistic diffuse thermal particles

Use `relativistic=true`, `particle_boundary=:mixed`, and one law per face,
for example `wall_laws=((law=:thermal, temperature=0.2), :specular)`.
Supply an integer `wall_seed`. Temperature is a positive scalar energy in
the stationary plate frame. The dimensionless value for a particle of
mass `m` is `θ = temperature/(m*c²)`.

The velocity distribution at a thermal plate is the outgoing normal flux of
the Maxwell–Jüttner momentum density. For `y = γ − 1`, the radial density
is proportional to `(y²+2y)*exp(-y/θ)`. The sampler draws Gamma shapes 2 and
3 with probabilities `1/(1+θ)` and `θ/(1+θ)`, respectively, then draws
the inward hemisphere cosine with density `2μ` and a uniform azimuth.
The mixture follows by weighting `exp(-γ/θ) d³p` by normal velocity in
the plate frame. [Relativistic momentum distribution](https://www.cambridge.org/core/journals/journal-of-plasma-physics/article/momentconserving-discontinuous-galerkin-representation-of-the-relativistic-maxwellian-distribution/B5AB4866DF600B066FDE21805DEFCFF4)

Each kick uses the stored subluminal velocity and deposits both drift legs
through the same wall point. Field source work and signed wall energy
exchange are separate. A plate can heat or cool the particles. The last
contact ledger reports ideal heat, signed velocity-rounding work and the
represented energy and momentum transfer. Schema 22, or 27 with the active
layer, binds the plate laws and seed and replays each contact from the
retained opening phase.

### Passive normal restitution

For classical motion with `particle_boundary=:specular`, provide
`normal_restitution=(left, right)` to set independent coefficients for the
plates.

```julia
state = YeeElectromagneticPIC(grid;
    shape=YeeTriangularCloud(0.0625), particle_boundary=:specular,
    normal_restitution=(0.75, 1))
init!(state, particles)
step!(state, particles, dt)
wall = yee_electromagnetic_diagnostics(state, particles).specular_wall
```

The coefficients use grid precision and lie in `(0, 1]`. One uses the
elastic sign flip on that face. Zero is excluded because the continued
drift requires strictly inward motion. A nonunit input must remain
distinct from one after conversion. An outgoing speed that rounds to
zero, a contact exactly at closing time, a second wall hit under the default
one-contact limit, or a final
center that rounds onto a plate rejects the whole step. The same closed
PEC and optional-layer configuration applies as for elastic reflection.

For the first-kicked normal velocity `u` and the selected coefficient
`e`, the exact departure velocity is `u_ideal = -e*u`. The outgoing leg
uses this velocity until the closing position rounds. The transverse rows
integrate both legs with their actual durations and the same tangential
velocity. The longitudinal row retains the exact signed end-to-end
cloud difference. The final Boris half-kick uses the rounded departure
velocity `u_stored` and the completed Yee fields.

For marker mass times weight `M`, ideal wall heat is
`M*(u² - u_ideal²)/2`. Signed velocity-rounding work on the ions is
`M*(u_stored² - u_ideal²)/2`. Their difference is the represented wall
energy transfer, which is nonnegative. `wall.wall_heat`,
`wall.velocity_rounding_work`, and `wall.wall_energy_transfer` report
these quantities as left/right pairs. Each contact entry includes the
three normal velocities and its exact energy receipt, and `entry.contact`
carries the marker, phase, position rounding and signed represented
wall momentum `M*(u - u_stored)`. Stationary wall mechanical work stays
zero. The field work in `last_work` continues to describe the represented
Yee current. `last_modified_energy_defect` and
`last_physical_energy_change` observe the stored state change, including
the effect of restitution.

A pair with a nonunit coefficient uses raw and archive schema 11. Restore
matches both represented coefficients and recomputes the contact receipts,
currents, final fields, and closing particles from the original opening
fields, positions and velocities. An omitted coefficient pair or `(1, 1)`
uses the original elastic schema 10.

### Bounded multiple wall contacts

Set `max_wall_contacts` to a positive integer above one with
`particle_boundary=:specular`. The limit applies to each marker in each
external step. This works with elastic reflection and with the existing
`normal_restitution=(left, right)`. The opening and closing positions
remain strictly interior, including after closing-position rounding.
A wall event exactly at an external step boundary or another contact
beyond the configured limit causes complete rollback.

Each contact time and departure velocity is exact. For successive
contacts, the normal velocity `uᵢ` arriving at a face with coefficient
`eᵢ` leaves as `uᵢ₊₁ = -eᵢ*uᵢ`. The next leg starts at the exact plate
position. Only the final departure is rounded for the closing half-kick.
Every exact leg contributes to both transverse current integrals. The
closing leg uses the once-rounded interior center as its deposition
endpoint, as in the one-contact map. The longitudinal differences
telescope to the signed end-to-end cloud difference. The current rows
still feed a single full Yee field update and the final Boris half-kick.

The ideal wall heat at each contact is `M*(uᵢ²-uᵢ₊₁²)/2` for marker
mass times weight `M`. It is nonnegative. The sole rounding correction
is `M*(u_stored²-u_final²)/2`, booked to the last contact. Earlier
contacts carry exact ideal momentum and zero rounding work. The last
contact includes the represented velocity correction in its momentum
entry. Summed over the marker's contacts, ideal heat minus the signed
rounding correction equals its nonnegative represented kinetic loss.
The per-face sum can include signed rounding even at an elastic last
face. The mechanical work of both stationary plates is zero.

`wall.legs` gives the latest ordered drift legs of reflected markers with exact
opening and closing times, positions, drift normals and deposition
endpoints. The contact receipts give elapsed times within the external
step. `stored_outgoing_normal` is present as a value only at the last hit
of a marker. Its last contact also gives the signed closing-position
rounding. `wall.represented_kinetic_loss` sums the stored loss across
the reflected markers.

Raw and archive schema 12 binds the contact limit and the elastic or
passive law. Restore rebuilds the original opening state, replays the
ordered legs, checks the complete contact and wall-energy receipts and
all three stored current rows, and verifies both kicks, the completed
field and the energy histories. A limit of one retains schema 10 or 11.
For a three-hit drift check, use unit length, duration `1/8`, opening
position `1/4` and first-kicked normal velocity `-24`. Elastic contacts
occur at `1/96`, `5/96` and `9/96`, in left/right/left order. The closing
position is `3/4` before the final kick. Independently integrate each
transverse leg and compare the longitudinal endpoint impulse. Also qualify
unequal restitution with an elastic closing contact, opening and closing
ties, budget exhaustion and tampered-leg rejection on restart.

### Independent plate laws

Use `particle_boundary=:mixed` and a left/right `wall_laws` pair to
choose each plate independently. The supported entries are `:specular`,
`(law=:restitution, coefficient=e)` with `0 < e ≤ 1`,
`(law=:restitution, coefficient=e, tangential=eₜ)` with `0 ≤ eₜ ≤ 1`, and
`(law=:thermal, temperature=(Tx, Ty, Tz))` with finite, positive
temperatures at grid precision. The [sheath law](#prescribed-thin-sheath)
adds a prescribed wall potential. A thermal plate may also specify the finite
mean tangential emission velocity `drift=(Uy,Uz)`. Any diffuse plate
requires `wall_seed`.
For two passive plates omit the seed. Use this configuration with closed
PEC fields, an optional conductive layer, and no capture or inflow.
Every marker opens and closes in the strict interior and can have at
most `max_wall_contacts` strict interior-time contacts per step.

```julia
st = YeeElectromagneticPIC(g; shape=YeeTriangularCloud(a),
    particle_boundary=:mixed, max_wall_contacts=4, wall_seed=71,
    wall_laws=((law=:thermal, temperature=(0.2, 0.1, 0.1)),
               (law=:restitution, coefficient=0.75)))
```

A diffuse plate samples an inward flux Maxwellian normal and two
Gaussian tangents with the prescribed means. The represented samples use the kinetic
thermal inflow scaling with particle mass. The random address includes
the accepted step, population, opening slot and marker ID, contact
ordinal, plate and Cartesian lane. Failed attempts and retries have no
live RNG to advance. Smooth passive contacts change only the exact
normal. Each leg integrates both transverse currents from its own drift
velocity. The longitudinal cloud differences still telescope from the
opening to the stored closing center. This current drives the full-step
Yee update between the two half-kicks.

For a marker of mass times weight `M`, a contact gives the wall the
signed heat `M*(|u_in|²-|u_out|²)/2` and vector impulse
`M*(u_in-u_out)` before the final store correction. The diffuse departure
uses the admitted represented samples in these expressions. Heat can
have either sign. The last contact records the signed kinetic correction
from rounding the final normal drift velocity for the closing kick. Each
tangent already comes from a represented opening velocity, thermal
sample or rough-plate rounding and carries straight into that kick. The reported final impulse
uses the actual stored drift velocity. For a drifting thermal reservoir,
`wall_work` reports `Uy*I_y + Uz*I_z` for each face using the represented
wall impulse, and `wall_frame_heat` is the remaining signed energy in the
moving reservoir's frame. Their sum is `wall_energy_transfer`. This
prescribes tangential particle flow at the fixed PEC plane. The contact
receipt is separate from field
current work and the closing kick's kinetic change.

Raw and archive schema 13 binds the individual laws, contact limit,
seed and, for diffuse sampling, RNG runtime. A model with a rough plate
(below) uses schema 16 instead. A drifting thermal reservoir uses schema 23,
or 24 when the transverse conductive layer is active. Zero drift keeps
the original stationary policy. Restore replays the latest
opening snapshot at the saved accepted step, checking every full-vector
contact and leg, all three current rows, both kicks, the closing field
and the energy history. It requires the same wall configuration.

### Prescribed thin sheath

```julia
st = YeeElectromagneticPIC(g; shape=YeeTriangularCloud(a),
    particle_boundary=:mixed, max_wall_contacts=4, wall_seed=71,
    wall_laws=((law=:sheath, wall_potential=-0.2, temperature=(0.1, 0.1, 0.1)),
               :specular))
```

This nonrelativistic boundary takes `V = φ_material − φ_edge`. The layer
has zero thickness and flight time. It changes the particle law at the
PEC plane and leaves Maxwell's boundary data unchanged. It prescribes a
voltage and one escaping marker for every marker reaching the material.
It does not solve for a floating voltage or a secondary yield.

Let `b = q V` and `K = m v_n² / 2` for the incident drift. The comparison
uses the represented factors exactly, independent of marker weight. A
particle with `K ≤ b` turns elastically, including the zero-flux tie.
Otherwise the normal kinetic energy at the material is `K − b`. For a
thermal flux the emitted normal energy has an exponential distribution
with mean `Tx`. Escape requires that energy to exceed `max(0, −b)`.
Conditioning the exponential on this threshold gives the edge energy

```text
K_return = −Tx log(U) + max(0, b),   0 < U < 1.
```

The edge speed rounds once and must retain positive material-side
energy. Unrepresentable releases reject the step. Tangents use the same
keyed Gaussian samples and optional drift as the ordinary thermal plate.
Zero voltage gives its thermal law. Each remaining leg uses the new
velocity for transverse current. The entering and returning charge cancel
at the plane, and the longitudinal path still telescopes.

In `yee_electromagnetic_diagnostics(st, particles).specular_wall.sheath`,
each active face reports the latest turned and transmitted counts, weight
and signed charge each way, material kinetic energies and opposite sheath
work on entry and return. Their kinetic difference equals the plate heat
before the last velocity store. The impulse includes the sheath and
material together. Other faces have a `nothing` entry. Schema 33 binds
this law, voltage, thermal settings and the existing mixed-wall replay.
Schema 34 also replays the transverse conductive layer.

### Tangential restitution on a passive plate

A rough plate `(law=:restitution, coefficient=e, tangential=eₜ)` keeps
the exact normal departure `-e*u_n`. Each stored tangential drift
velocity `vₜ` leaves as `round(eₜ*vₜ)`, the nearest grid-precision value
of the exact product. The law is defined on this stored tangent, just as
a diffuse plate's tangents are stored samples, so the rounding belongs to
the law rather than to the final store correction. Because `|eₜ*vₜ| ≤ |vₜ|`
and nearest rounding is monotone, `|round(eₜ*vₜ)| ≤ |vₜ|`. The contact
heat `M*(|u_in|²-|u_out|²)/2` is therefore nonnegative, and the plate
receives the vector impulse `M*(u_in-u_out)`, including the tangential
components. The next leg's transverse current uses the new tangents.
Coefficients must stay distinct from one at grid precision unless they
equal one, and a nonzero coefficient must not round to zero. A coefficient
`eₜ = 1` selects the smooth law, so such a model keeps schema 13 and its
receipts unchanged. The tangential coefficient needs no seed.

Raw and archive schema 16 is selected whenever either plate is rough and
uses the event policy
`:stationary_mixed_tangential_restitution_bounded_reflection`. The saved
laws, including `tangential`, must equal the destination's, and restore
replays the opening snapshot exactly as for schema 13.

### Reflecting walls with the transverse conductive layer

The stationary `:specular` and `:mixed` policies accept a nonzero
[`conductive_layer`](YEE_TRANSVERSE_CONDUCTIVE_PIC.md). This includes
classical bounded multiple contacts, restitution, rough and diffuse plates,
and relativistic single-contact specular, passive and thermal walls. One step applies
the first damping half-step to the opening field. The first Boris half-kick
gathers from that damped field. The reflected drift, contacts, wall receipts
and the three current rows are then built exactly as without a layer, and
one full Yee update uses that current. The final Boris half-kick gathers
from the sourced field. The second damping half-step follows, and the fields,
particles and ledgers then publish together. The wall laws and contact
receipts do not depend on the field beyond the first kick.

The layer ledger keeps its per-face loss from both half-steps. Its source work
is the exact `dx/2*sum(J*(E_before+E_after))` over the sourced map, where
`E_before` is the first-damped field and `E_after` is the sourced field before
the second half-step. `last_work` is that value rounded once.
The field defect is `ΔU + loss + work`, measured from the undamped opening
field to the damped closing field. `last_physical_energy_change` rounds the
complete `Δ(K+U)` between the same stored states. The relativistic kinetic
term uses the stored physical velocities and their Lorentz factors.
`last_modified_energy_defect` keeps its meaning. A layer with both faces
disabled selects the unlayered map and schema.

Raw and archive schema 17 covers the classical stationary reflecting laws
with an active layer. Drifting thermal and sheath plates use 24 and 34
respectively. Relativistic active layers use schemas 25–27 for the
lossless, passive and thermal laws. The event policy names the wall law. The opening snapshot holds the
undamped opening field. Restore replays the first damping half-step, the
contacts and current, the sourced field, both kicks and the second half-step.
It then checks both face losses, the exact source work and the field defect
against the saved layer ledger, along with the closing field, the particles and
the energy histories. The classical schemas 10–13 and 16 and relativistic
schemas 20–22 keep their unlayered meaning. Each
schema restores only into a destination that has the same wall laws and layer.

## Long open plasma

[`open_yee_plasma.jl`](../benchmark/open_yee_plasma.jl) follows a plasma of 512 electrons
and 512 ions between two open plates. Both plates emit a Maxwellian with the density and
temperature of the plasma, so the plasma should stay as it is. The run lasts 80 ion transits,
or 51,200 steps, and its limits were fixed beforehand. It [passed all of them](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51266927237)
at `04a19a04` without and with an absorbing layer.

| Quantity | Limit | Without a layer | With a layer |
| --- | ---: | ---: | ---: |
| Mean density of electrons and ions | 1 ± 0.05 | 0.979, 0.981 | 0.977, 0.978 |
| Largest change of a mean temperature | 0.05 | 0.029 | 0.031 |
| Charge of plates and plasma | 0 | 0 | 0 |
| Markers without a record | 0 | 0 | 0 |
| Energy created, relative to the plasma | 0.05 | -0.0008 | -0.0013 |
| Late over early field energy | 2 | 0.991 | 0.941 |

The largest Gauss residual was 1.4e-14. A copy loaded from a file at step 44,800 reached the
same final state bit for bit. Without a layer the energy of the waves rose until about time 1000
and then stayed near 0.3. With a layer it stayed below 0.01. The live Julia objects took at most
38 MB throughout.

## Tests

Each file takes complete steps and compares fields, particles, wall receipts
and work terms with a second evaluation in rational numbers. Each also covers
restart and refused input.

| File | Coverage |
| --- | --- |
| [`yee_electromagnetic_pic.jl`](../test/models/yee_electromagnetic_pic.jl) | event-free steps, conductive layer, relativistic motion, order in time |
| [`yee_electromagnetic_walls.jl`](../test/models/yee_electromagnetic_walls.jl) | specular, passive, rough, thermal, drifting and sheath walls, repeated contacts |
| [`yee_electromagnetic_open.jl`](../test/models/yee_electromagnetic_open.jl) | terminal and drift capture, prescribed births, thermal and scheduled sources |
