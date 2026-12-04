# Persistent adaptive Yee hybrid PIC

`AdaptiveYeeHybridPIC(mesh, magnetic, ions, nq; dt, edge_atol, face_atol,
position_atol, velocity_atol, max_iterations, max_orbit_iterations,
resistivity=nothing, electron_heat=nothing, electron_diffusivity=nothing,
electron_heat_flux_cap=nothing, electron_pressure=nothing,
electron_diffusion_substeps=nothing)`
owns the completed state of the
[coupled adaptive Hall and ion step](ADAPTIVE_YEE_HYBRID_STEP.md).
The domain is fully periodic. The closure uses normalized
unit magnetic permeability. Supply a strictly positive fixed ion charge
density as a scalar or a vector in canonical leaf order. To recompute
density during each coupled solve, pass
[`AdaptiveYeePathIonDensity(background)`](ADAPTIVE_YEE_PATH_ION_DENSITY.md).
That policy uses the accepted ion trajectories to accumulate exact
charge weighted by each leaf's fraction of the interval. It divides by the
leaf volume and adds the specified positive background.
Ion records, face fluxes and solve controls follow the coupled step's
admission rules. The constructor starts at time and step zero with a
stationary nodal deposit, zero applied electric field and an empty receipt.

`step!(model)` advances at the configured positive represented duration
`model.dt`. An explicit `step!(model, dt)` checks that a positive interval
represents the same duration. A zero interval, including signed zero,
preserves the previous accepted fields, clock, current and receipt. Successful
positive steps replace one complete phase after the original coupled checks,
including agreement of the new initial nodal charge with the previously
accepted charge. If the solve or clock cannot advance, the accepted state
remains available for inspection or retry.

`adaptive_yee_hybrid_state(model)` returns detached copies of the clock,
fixed duration, exact face fluxes, stored applied electric edge field and
ordered ion records. It also returns the latest lifted `paths`,
`current` with both nodal charge vectors and the integrated edge impulse,
and the signed work `receipt`. With path density, the snapshot includes
the exact `live_leaf_charge` and the `ion_charge_density` used by the
accepted Hall solve. The clock uses repeated additions in the
mesh precision. The model serializes operation ownership across stepping,
regridding, inspection and checkpoint IO. An overlapping operation raises
an error.

## Electron Joule heat

Set `electron_heat` to a nonnegative initial energy density and enable
resistivity or diffusion. The heat density may be uniform or indexed by
canonical leaf. The model multiplies it by the exact leaf volume and stores
extensive energy. If resistivity is active, each accepted step adds the local
Whitney Joule work from the same current used by the field solve. The sum of the
increments equals `ohmic.joule_work` exactly. Together with the magnetic
and ion kinetic changes it closes the existing signed residual-work
identity. This Joule reservoir is passive.

The snapshot includes `electron_heat.energy` and
`electron_heat.deposited` in canonical leaf order, together with
`electron_heat.previous` at the start of the latest physical step.
The initial snapshot has zero deposits and no predecessor.

## Barotropic electron pressure

Set `electron_pressure=κ` with a finite positive coefficient to enable
`p = κ n²/2` in normalized charge-density units. This option uses ideal
Hall and `AdaptiveYeePathIonDensity` on a periodic hierarchy. It
uses its own electron energy. Omit the separate heat reservoir,
diffusion and power source. An exact zero coefficient selects the
original pressureless step.

The existing Whitney nodal shapes give exact positive lumped volumes
`Vᵥ`. Each tetrahedron contributes one quarter of its volume through
each local nodal lift. The same weights integrate the fixed background
into its nodal charge `Qbgᵥ`. At each endpoint, the actual deposited
live charge supplies `nᵥ = (Qᵥ+Qbgᵥ)/Vᵥ`. Both endpoint densities must
be positive. The Hall normalization continues to use its independently
assembled positive leaf path density. The persistent model reuses the
exact nodal volumes and background charge on the accepted hierarchy.

The pressure contribution to the synchronized edge-field target is the
negative gradient of `κ*(n_before+n_after)/2`. Its exact curl and its
work against the Ampère current vanish. Along the accepted ion paths,
`Q_after-Q_before = Gᵀ*I` for the **integrated** edge impulse `I`.
Consequently the pressure target's work on the ions is the negative
change of the exact electron energy `κ*sum(Vᵥ*nᵥ²)/2`. The edge residual
accounts separately for the represented electric solve, including any
rounding of the total electric field. The reported coupled energy
includes magnetic energy, ion kinetic energy and barotropic electron
energy, with the same field and orbit residual-work terms.

The detached snapshot's `electron_pressure` record includes the exact
gradient cochain, before and after electron energies, pressure target
work on the ions and the total coupled energy change. Initialization
computes stationary electron energy from the loaded charge.

## Electron heat diffusion

With the heat reservoir enabled, set `electron_diffusivity` in units of
length squared per time. Supply a finite nonnegative scalar for isotropic
diffusion or a tuple in Cartesian axis order for fixed diagonal diffusion.
Equal entries select the scalar policy. Omission or all-zero coefficients
select Joule heating alone. The thermal law uses a fixed,
uniform heat capacity per unit volume, so temperature is proportional to the
leaf energy density `u_i=E_i/V_i`. A diffusion step follows the accepted Joule
deposit and uses its resulting energy densities simultaneously.

An interior face segment or periodic seam with area `A` transfers
`h κₐ A (u_i - u_j) / d` from its left leaf `i` to its right leaf `j`.
Here `a` is the face normal axis and `d` is the sum of the two normal
half-widths. An axis with zero coefficient has zero transfer. At a refinement interface,
each positive-area fine segment contributes once. The sum of the paired
increments is exactly zero. A seam joining a leaf to itself contributes no
exchange. This is a two-point cell-mean flux using the projected normal
distance. Accuracy for transverse gradients across refinement interfaces
remains to be qualified.

The configured interval is accepted only when every leaf satisfies
`h Σ_f κ_axis(f) A_f / d_f ≤ V_i`, summed over the faces of leaf `i`. The normalization gives a convex
combination of the post-Joule densities, preserving their range and
nonnegative energies. A remesh that violates this bound is rejected before
publication. Diffusion introduces no extra source term in the field or ion
advance. The detached `electron_diffusion` vector records the net signed
energy transferred into each leaf. It is zero in an initialized or pending
remesh phase. `last_physical_electron_diffusion` preserves the previous
physical step's transfer on the original hierarchy.

Diffusion also runs with zero or omitted resistivity. In that mode all leaf
Joule deposits are zero, and the field and particle advance uses the ideal
Hall operator. Raw and archive schemas 16 and 17 replay the passive heat
transfer with prescribed or path-derived ion density. Schema 18 replays
the remesh phase. These schemas accept uniform or regional diffusivity.

### Fixed regional diffusivity

A vector supplies one scalar or three directional diffusivities per leaf in
canonical order. The coefficients are fixed in space. A face normal to an axis
uses the two half-cell thermal resistances `w_left / (2 κ_left)` and
`w_right / (2 κ_right)` for that axis. The face transmits `h A` divided by
their sum. Either zero coefficient insulates the face, and a wholly insulating
vector disables diffusion. The positivity bound uses these actual face weights.

The model combines equal sibling profiles at their common parent. Refinement
inherits the enclosing region's coefficients. Coarsening requires each new
leaf to fit in one canonical region. With nonzero resistivity, raw and archive
schemas 13 and 14 retain the regional coefficients and replay the latest
transfer. Schema 15 also replays the pending remesh sequence. Construct the restore target on
the saved mesh with equivalent per-leaf coefficients. The canonical regions
match even when the original mesh has a different refinement.

For two unit cubes on a periodic x axis with coefficients `(1,0,0)` and
`(4,0,0)`, interval `1/4`, initial energies `(1,0)`, and zero Joule work,
the two x faces each transfer `2/5`. The final energies are `(1/5,4/5)`.
The same setup with either normal coefficient zero leaves the initial
energies intact. Hosted qualification of these controls and remesh replay
remains open.

### Bounded Spitzer diffusivity

Pass a named tuple as `electron_diffusivity` to use a single scalar
Spitzer law on every leaf.

```julia
diffusivity = (
    reference_temperature = 1,
    reference_diffusivity = 1//8,
    maximum_diffusivity = 1//2,
)
```

The three values must be finite and positive, and the maximum must be
at least the reference diffusivity. Temperature uses the fixed-capacity
normalization `θ=E/V`, so supply the reference temperature in those same
units. Both diffusivities have units of length squared per time.
The law evaluates `κ=min(κ_max, κ_ref*(θ/θ_ref)^(5/2))` after the accepted
Joule deposit. Below the cap it uses a downward-rounded mesh-precision
mantissa for the power factor with an exact rational scale.

The default `discretization=:cell_resistance` evaluates the law on each
leaf and combines the two half-cell resistances. At zero temperature the
coefficient is zero. A face adjoining a cold leaf is insulating until
Joule deposition or a remesh adds heat to the leaf. All face transfers use the
same post-Joule snapshot, including at refinement interfaces and periodic
seams. The fixed positivity bound uses `κ_max` on both halves of each
face. Lower actual diffusivity and the optional face flux cap only reduce
those weights. The paired transfers preserve the post-Joule energy sum
and keep leaf densities within their post-Joule range.

Schemas 22 and 23 bind this law for prescribed and path-derived ion density.
They retain the original heat input and replay the Joule deposit and
nonlinear transfer. Schema 24 replays the physical origin and remesh
sequence. Each remesh transfers heat by exact overlap and rebuilds the
fixed positivity bound from the same maximum diffusivity. These schemas
also accept the existing face flux cap.

#### Cold leaves with interpolated face temperature

Add `discretization=:face_temperature` to the Spitzer tuple to allow heat
flow into initially cold leaves. Write `w_l,w_r` for the left and right
cell widths normal to a face segment. Interpolation between the two cell
centers gives `θ_f=(w_r θ_l+w_l θ_r)/(w_l+w_r)`. A single scalar
coefficient `κ(θ_f)` then supplies the transfer
`2h A κ(θ_f)(θ_l-θ_r)/(w_l+w_r)`. Both temperatures and the diffusivity
come from the same post-Joule state. The optional face cap still applies.

With a hot and cold neighbor the face temperature is positive, so the
face carries heat toward the cold cell. Since `0 ≤ κ(θ_f) ≤ κ_max`, the
same bound on total outgoing weights gives a convex update of each leaf
temperature. Opposite signed increments on the common face give exact
conservation of total heat. Schemas 25 and 26 replay this policy for
prescribed and path-derived ion density. Schema 27 replays a completed
remesh with the same policy and positivity check. Cold-front convergence,
including at refinement interfaces, still needs independent qualification.

### Prescribed external electron heat

Set `electron_heat_power_density` to a nonnegative scalar or a 3D array
with shape `mesh.nbase`. Every refined leaf inherits the power density
of its base cell. Supply the initial reservoir with `electron_heat`, which
may be zero. An all-zero source uses the existing configuration.

The accepted interval of represented length `dt` adds exactly
`dt * leaf_volume * power_density` to each leaf after Joule deposition
and before any diffusion. The Joule receipt still measures only Ohmic
work. The external source can operate with zero resistivity and zero
diffusivity. The heat remains in the passive reservoir.

`adaptive_yee_hybrid_state(model).electron_external_heat` reports the
base profile, `next_leaf_supply` in canonical leaf order, the latest
physical step's total supply and the exact cumulative supply. A remesh
rebuilds the per-leaf supply from the original profile and preserves the
total per step. Remeshing and rejected steps add no heat.

Schemas 31 and 32 bind the original power profile and replay the
latest heat update with either density policy. Schema 33 also
replays the pending mesh sequence. Restore requires the same
external power and, when active, the same diffusion and resistivity.

Use `electron_heat_envelope=(times=(0, 1, 2), gains=(0, 1, 0))` to apply
a nonnegative piecewise-linear pulse with zero gain outside its knots.
The source integrates the pulse at exact represented times
`(step-1)*Q(dt)` and `step*Q(dt)`. The prefix integral accounts for
knot crossings even within one macro interval. Diagnostics derive the
last and cumulative deposited energy from that integral. The example
applies one unit of exposure time on its full interval. With a unit
cell, power density 2 and `dt=1/2`, the four additions are
`1/4, 3/4, 3/4, 1/4`.

Pulsed sources use schemas 34–36. They retain the represented knot times
and gains alongside the base-cell power profile and replay the latest
step and any remesh. A pending remesh preserves the pulse time and
cumulative supply.

### Constant tensor transport

Use a symmetric positive-semidefinite Cartesian tensor and a physical
displacement `δ` no larger than half the shortest period.

```julia
electron_diffusivity = (
    tensor = ((1, 1, 0), (1, 1, 0), (0, 0, 0)),
    displacement = 1,
)
```

An exact LDLᵀ factorization expresses the tensor as
`K = Σ a_s u_s u_sᵀ`, with `a_s > 0` and `max(abs, u_s) = 1`.
For each direction the method translates the source leaf by `δ*u_s`
on the periodic mesh. An intersection of volume `V` with a destination
leaf provides one symmetric exchange weight `dt*a_s*V/δ²`. Its heat
transfer is that weight times the difference between the two original
post-Joule heat densities. Each signed transfer appears with opposite
signs in the two leaves. With a cap, the projected area used for this
link is `V/δ`. A zero tensor selects the ordinary nondiffusive policy.

Every leaf must have total incident weights no larger than its volume.
This gives a convex density update, including for initially cold leaves.
Total heat and uniform density are preserved exactly. On a uniform
grid aligned with the shift, the unlimited update is a centered second
difference along each direction. On a refined mesh the shifts are
projected onto piecewise-constant leaf averages. Check joint mesh and
displacement refinement to assess convergence to local tensor diffusion.
The tensor is fixed in the Cartesian frame.

Schemas 28 and 29 bind the tensor and displacement with prescribed and
path-derived density. Schema 30 replays the translated overlap stencil
and positivity admission on each historical hierarchy in a pending regrid.

### Field-aligned transport

Use a positive finite parallel thermal diffusivity `κ` with dimensions of
length squared per time and a positive physical displacement `δ` at most
half the shortest period.

```julia
electron_diffusivity = (parallel_diffusivity = 1 // 16, displacement = 1 // 2)
```

After the coupled Hall solve, the heat substep freezes its accepted endpoint
magnetic face cochain. The magnetic direction in each source leaf comes from
the exact volume average of the Raviart–Thomas field reconstructed on that
leaf's tetrahedra. An affine field has its exact tetrahedral average at the
centroid. Joule deposition and any configured constant or pulsed supply enter
the reservoir before heat is exchanged. The resulting heat remains passive.

For a nonzero leaf mean `B`, the two translated copies use
`±δ B / max(abs, B)`. Each overlap of volume `V` with another leaf contributes
one paired exchange coefficient
`dt κ max(abs, B)² V / (2 δ² (B·B))`. That coefficient multiplies the difference
of the original post-deposition heat densities. Both leaves receive equal
and opposite transfers. Reversing `B` exchanges the two translations. A
zero leaf mean initiates no overlaps, although another leaf's translation
can still couple to it. A uniform nonzero direction gives the same operator
as the fixed rank-one tensor `κ B Bᵀ/(B·B)` at the same displacement.

With a cap `F`, each half-weight overlap can transfer at most
`dt F V/(2δ)`. The two periodic copies can coincide at a half-period shift
and still contribute only their combined full weight and area. Different
source leaves can connect the same pair with distinct projected overlap
volumes. Their contributions add, each with its own share of the projected
area. The sum of all incident weights must be no greater than the receiving
leaf's volume, even when the cap would reduce the actual flux. This gives
a convex density update and exact heat conservation. A failed bound rejects
the whole step before fields, ions, heat or time are published.

Schemas 39 and 40 bind the aligned law for prescribed and path-derived
density. Same-mesh raw and archive restore reconstruct the accepted Hall
endpoint and repeat the heat step from its original stored heat. Schema 41
replays the original physical step before applying the retained regrid
sequence. Regridding transfers heat by exact volume overlap, takes no
physical source interval, and carries zero transport on its stationary
phase. The next step checks the incident-weight bound on its own accepted
magnetic cochain. This leaf-averaged nonlocal operator needs joint decreasing
displacement and mesh size to assess convergence to local field-aligned
diffusion. Hosted qualification is pending for fixed-tensor equivalence,
field reversal, coincident images, zero-field and cold leaves, variable
coarse/fine overlaps, capped and uncapped rejection and replay, and
complete-step cost.

#### Bounded Spitzer transport along the field

Use the bounded Spitzer coefficient inside the aligned configuration.

```julia
electron_diffusivity = (
    parallel_diffusivity = (
        reference_temperature = 1,
        reference_diffusivity = 1 // 64,
        maximum_diffusivity = 1 // 16,
    ),
    displacement = 1 // 2,
)
```

After Joule deposition and any external power, freeze each leaf's normalized
temperature `θ = E/V`. For each translated overlap between leaves `l` and
`r`, use the exact arithmetic midpoint `θ_link = (θ_l + θ_r)/2`. Both leaves
share the coefficient `κ(θ_link)`, so mirrored overlaps use the same
temperature even when they were generated by different source directions.
The coefficient follows the scalar Spitzer law with the same exact cap
comparison and downward-rounded mesh-precision mantissa below the cap.
The scalar law's Cartesian face discretization choices do not apply to
translated overlaps.

Each overlap retains the existing direction, displacement, volume and half
weight. Replace the fixed parallel diffusivity in its exchange coefficient
with `κ(θ_link)`. A hot leaf can transfer heat to a cold one along an admitted
link. Two cold leaves have no transfer. A zero magnetic leaf mean continues
to initiate no links. The update uses a single temperature snapshot for all
links, so transfer enumeration does not change the exchange. The optional
flux cap remains `dt F V/(2δ)` per half-weight overlap.

The positivity check sums the incident weights computed with `κ_max` on
the realized magnetic graph. This worst-case check applies even to a zero
heat reservoir or a link with zero temperature difference, and before any
reduction by the flux cap. Since every actual weight is bounded by its
admitted maximum and each transfer has an equal and opposite partner, the
update preserves the heat sum and keeps temperatures within the range of
the frozen snapshot. Failure rejects the whole step.

Schemas 42 and 43 retain the aligned Spitzer parameters for prescribed and
path-derived density. Schema 44 replays the original physical step and
ordered remesh sequence. Raw and archive restore recompute the original
Hall cochain, Joule and external heat, and projected transfers from the
saved opening state. Remesh itself transfers the accepted heat by overlap
and records zero physical transport. Fixed aligned transport retains
schemas 39–41.

Hosted checks are pending for the exact linked temperature, hot–cold flux,
saturation against fixed aligned transport at `κ_max`, the cap and worst-case
positivity rollback, magnetic reversal, and fixed or remeshed continuation.
Continuum and cold-front convergence need independent mesh, displacement,
and timestep refinement for this finite-stencil policy.

### Face heat-flux cap

Set `electron_heat_flux_cap=F` to a finite positive energy per unit face
area and time. For each face segment, the same two-point law computes
the signed transfer. Its magnitude is bounded by `h A F`, and both
leaves receive opposite increments. The bound preserves the direction
of heat flow and reduces the corresponding convex weights. The original
positivity condition still applies to the unbounded face weights.

For two unit cubes on a periodic x axis with diffusivity `(1,0,0)`,
interval `1/4`, initial heat `(1,0)`, zero Joule work and cap `1/2`,
each x face transfers `1/8`. The final energies are `(3/4,1/4)`.
Refinement recomputes each segment's cap from its area. For fixed
diffusivity, schemas 19 and 20 bind the cap for prescribed and path-derived
density. Schema 21 also rebuilds the historical meshes and replays the
latest physical transfer.

### Level-local diffusion substeps

The single diffusion pass needs `h Σ_f κ A_f/d_f ≤ V_i` on every leaf, so
the finest leaves limit the whole hierarchy. Set
`electron_diffusion_substeps` to split the diffusion stage into equal
leaf substeps:

- a positive integer `m` gives every leaf `m` substeps;
- `:level` gives leaf `i` the count `m_i = 2^(ℓ_i-ℓ_min)`, where `ℓ_min`
  is the coarsest leaf level of the current hierarchy;
- `(base=m, per_level=flag)` gives `m_i = m 2^(ℓ_i-ℓ_min)` when `flag`
  is true and `m_i = m` otherwise.

`m=1` without level scaling is the single pass and keeps the existing
schemas. Each face segment `e` between leaves `l` and `r` uses
`m_e = max(m_l, m_r)`. The hierarchy is dyadic, so `m_e` is a multiple of
both leaf counts, and every count divides `M = max_i m_i`. The stage runs
`M` ticks. At tick `k` a face acts when `k` is a multiple of `M/m_e`, with
transfer `(X_e/m_e)(ū_l-ū_r)`, where `X_e = 2hκA/(w_l+w_r)` (or the series
form for regional coefficients) is the full-step exchange. Each `ū` is the
density held from the start of the leaf's current substep. With a flux cap
the transfer is clipped to `±hFA/m_e`. A leaf applies its accumulated face
transfers at the end of each of its own substeps and then refreshes its
held density. A coarse leaf thus holds piecewise-constant time data while
its fine neighbor subcycles, and it receives the sum of the fine face
transfers as a flux register.

Every face transfer enters its two leaves with opposite signs, so the
total energy is exactly conserved. Within one substep of leaf `i`, each
incident face contributes a total weight `X_e/m_i`, so the per-leaf bound
`h Σ_f κ A_f/d_f ≤ m_i V_i` keeps every new density a convex combination
of held densities. That preserves nonnegativity and the initial density
range, and the cap only reduces these weights. With equal counts `m`, the
stage equals `m` single passes at `h/m`. With all counts 1, it equals the
single pass. Joule work and external heat enter before the subcycled
stage. The per-substep bound is checked when the model is built and at
each regrid or restore, where a failure rejects the construction, the
regrid or the restore. A negative leaf energy during the stage rejects
the whole step.
`adaptive_yee_hybrid_state` reports the per-leaf counts as
`electron_diffusion_substeps`.

Subcycling requires a scalar, per-axis or per-leaf face diffusivity.
Spitzer, tensor and field-aligned laws are rejected, as are zero
diffusivity and all-zero regions. Regrid and restore recompute the counts
from the levels of each hierarchy. Fields and ions still advance with the
single global `dt`.

## Regrid an accepted boundary

An active resistivity profile follows the same exact intensive transfer
as prescribed charge density. Refinement inherits the parent value and
coarsening requires equal contributing values. A pending remesh exposes
`last_physical_ohmic` alongside the signed mesh work. Its stationary state
has zero Joule work. If the electron reservoir is enabled, the remesh
integrates each old leaf's energy density over exact positive-volume
intersections with new leaves. Total electron energy is conserved
through refinement and coarsening, including coarsening of uneven heat.
`last_physical_electron_heat` retains the original deposit and its
predecessor on `physical_refinements`.

`regrid!(model, mesh)` replaces the hierarchy at the accepted clock and
step on the same fully periodic domain, with the same base cell counts
and precision. Magnetic flux transfers by exact Raviart–Thomas
integration, with checks of the original integrated magnetic divergence
and periodic seam fluxes. The ions' represented positions, velocities,
charges and masses remain unchanged. The new hierarchy receives their
stationary nodal deposit and zero edge impulse. It uses zero applied
electric field because there is no new physical step on this mesh.

A fixed ion-density profile or a stationary path-density background
transfers exactly as a piecewise-constant function. Refined leaves
inherit the source values. A coarsening that would merge different
values rejects the regrid. With path density, the stationary ion
deposit must leave every destination leaf's total density positive.
Supplying the same canonical hierarchy preserves the accepted phase.

While a regrid is pending, the state exposes `last_regrid` with the
signed magnetic mesh work `½ b_newᵀ M₂_new b_new - ½ b_oldᵀ M₂_old b_old`.
`mesh_work` sums this exchange over consecutive regrids since the
previous physical step. The transferred phase has no physical
`receipt`. The most recent physical receipt and its original hierarchy
remain available as `last_physical_receipt` and `physical_refinements`.
The next accepted positive step starts on the replacement mesh and replaces this pending
history with its own physical receipt. Neither the remesh nor a failed
advance changes the physical clock.

With barotropic pressure, the replacement hierarchy rebuilds the nodal
volumes and background charge and redeposits the same ions. A target with
nonpositive total nodal density rejects the remesh. The difference
`U_new-U_old` in the exact barotropic electron energy is the signed
electron mesh work. No pressure impulse or physical compression occurs
during the remesh. The latest before/after energies and difference are
in `last_regrid.electron_pressure`. The cumulative `pressure_mesh_work`
telescopes back to the physical origin, and `coupled_mesh_work` is the
sum of magnetic and electron mesh work. The snapshot also retains
`last_physical_electron_pressure` from the original hierarchy.

## Checkpoint and continuation

`save_checkpoint(path, model)` uses the package's atomic raw checkpoint
writer. Schema 1 stores the fixed-profile configuration. Schema 2 binds
the path-density background and stores both accepted density vectors.
Construct a target with the same mesh precision, canonical hierarchy,
density configuration, represented fixed interval, and all six solve
controls. Then call `load_checkpoint!(target, path)`. The
target can start with zero magnetic flux and an empty ion vector. Its
accepted state is replaced only after validation of the incoming phase.

The checkpoint stores the latest accepted phase and the preceding magnetic
and ion input to that step. Before publishing a restore, the reader checks
the complete configuration and field types and reproduces the saved clock
from its represented duration and step count. For a positive completed
step, it reruns the original coupled solve from the preceding input.
The saved magnetic curl increment, applied electric field, stored ion
endpoints, exact lifted trajectories, deposited current and signed work
receipt must match that replay. Schema 2 also checks positivity, the
leaf charge-to-density conversion, and exact agreement of total
residence charge with the nodal deposit before solving the replay.
The original nodal continuity,
magnetic divergence and work gates run again during replay. An initial
checkpoint is verified through the canonical zero-step deposit. Save
performs the same validation before the file is published.

The format retains one transition of evidence. A continuation advances
from the restored accepted state without a startup kick or a field refresh.

Use `archive_run(path, model; rng_seed)` to add run provenance and the
schema-4 archive checksum to the same model payload. The archive
stores exact rationals in Julia's serialized state. `load_archive(path)`
verifies the archive and returns its provenance and saved payload.
`load_archive!(target, path)` verifies the checksum before decoding the
inner payload and applies the same matching configuration and latest-step
replay as the raw reader. An archive becomes visible only after its
complete file has been written. A failed restore preserves the target's
accepted phase.

For a pending regrid, schema 3 stores the latest physical origin,
its hierarchy and density policy, and the ordered replacement
hierarchies. Construct the restore target on the final hierarchy with
the matching density configuration. Restore verifies the physical
origin, replays each exact transfer and stationary redeposit, and
checks the final configuration, phase and signed mesh work before
publishing the replacement. After a positive step on that hierarchy
the fixed-phase schema 1 or 2 applies again. The archive uses the same
schema-3 payload under its existing checksum.

With nonzero resistivity, schemas 4 and 5 retain the prescribed-density
and path-density layouts with the exact resistivity and the resistive
cochain and Joule work. Schema 6 also retains the physical origin and
pending remesh sequence. Restore replays the physical work and the
transferred resistivity before publishing. Ideal runs without a heat
reservoir use schemas 1–3. With the electron reservoir, schemas 7 and 8
store prescribed- and path-density phases. Schema 9 stores a pending
remesh with its physical origin. Construct a target with the same heat
policy, for example `electron_heat=0`. Replay recomputes every local
deposit and transfers the saved reservoir through the mesh sequence.
It verifies both the represented energy balance and the full rebuilt
phase before publishing. With nonzero resistivity, uniform diffusion uses
schemas 10 and 11 for the two density policies and schema 12 for a pending
remesh. Regional and ideal diffusion use the schemas described above.
The restore target must have the same exact diffusivity and heat-flux cap,
if configured. Replay rebuilds
the diffusion stencil on each historical hierarchy, recomputes the latest
step's Joule inputs and diffusion transfer, and validates the accepted
reservoir before replacing any part of the target.

Subcycled diffusion uses schemas 45 and 46 for prescribed and path-derived
density, whatever its Joule, external-heat, cap or regional options. Schema
47 is the pending remesh. The configuration appends
`electron_diffusion_substeps=(base=m, per_level=flag)` after the optional
heat-flux cap. Replay rebuilds the counts on each hierarchy and repeats the
subcycled transfer. Models without substeps keep their earlier schemas and
configuration keys.

Barotropic pressure uses schema 37 for fixed-phase raw and archive checkpoints.
The restore target must supply the same coefficient, hierarchy and
path-density background. Replay rebuilds the pressure form from the
original geometry and repeats the accepted coupled step from the
stored predecessor, including the pressure cochain and electron work.
For a pending remesh, schema 38 retains the schema-37 origin, ordered
replacement hierarchies, latest electron mesh-work report and cumulative
electron mesh work. Replay redeposits stationary charge and rebuilds the
pressure form on each hierarchy. Load verifies all mesh work before
publishing the final phase.

## Qualification

The phase lifecycle and restart routes have source review. Hosted
validation should exercise initialized and completed round trips in both
formats, uninterrupted versus restarted continuation, and a winding
orbit with nonzero signed work. Check both mesh precisions, a detached
accessor, zero-step and failed-step rollback, and rejection of overlapping
operations. Exercise archive checksum failure and rejection of changed
topology, density, controls, clock, paths, current, endpoints or work
even when the archive checksum is valid. Compare refinement and
coarsening against direct face and charge integrals, check signed mesh
work across consecutive replacements, and exercise pending remesh
restart, continuation and rejected nonconstant coarsening. For path density, include
an empty leaf, a signed path that violates positivity, and a changed
leaf-residence vector with the same total charge. Measure replay cost
separately from normal stepping.

For barotropic pressure, check a uniform-density zero gradient and a
nonuniform winding trajectory across a refinement interface. Independently
integrate the nodal basis volumes and compare the exact pressure work
to the electron energy change. Exercise the represented electric residual,
nonpositive-density rejection and failed-step rollback. Compare
refinement and coarsening with direct nodal-volume and pressure-energy
calculations. Check telescoping work, a tampered pressure mesh ledger,
and raw and archive continuation across several pending remeshes.

Resistive qualification is pending. Check analytic uniform-mode damping,
a two-leaf weighted Gram assembly with a zero-resistivity region, the
paired ion and magnetic work, and raw and archive continuation and
tamper rollback for each resistive schema. For passive heat, independently
integrate the one- and two-leaf Whitney quadratic forms and check zero
deposit on inactive leaves. Compare a nonuniform reservoir after
refinement and coarsening against exact overlap integrals. Exercise
stationary state, rejected steps and remeshes, and raw and archive
continuation and corruption rejection for schemas 7–9.

For diffusion, compare exact two-leaf and mixed-level face transfers, including
paired periodic seams, the zero exchange of self-seams and a zero
directional coefficient. Check equal entries against the scalar policy,
uniform heat, the positivity limit and rejected refined meshes, conservation over
multiple steps, and raw and archive replay with altered diffusivity or
transfer rows. For capped diffusion, check both signs of a gradient, the
exact cap and the uncapped branch, segment-area scaling, unchanged uniform
heat, and continuation and altered-cap rejection for schemas 19–21.
For Spitzer diffusion, check the reference and saturated regimes, the
insulating cold limit, a post-Joule coefficient change, and an independent
two-leaf series-resistance transfer with and without the face flux cap.
Check rejection from the maximum-based bound on the original and refined
meshes, and replay and altered-law rejection for schemas 22–24.
For interpolated face temperature, compare two unit-volume periodic leaves
with `(θ_l,θ_r)=(1,0)`, `h=1/4`, `θ_ref=1/2`, and `κ_ref=κ_max=1`.
Each of the two common faces transfers `1/4` without a cap or `1/8` with
cap `1/2`. Check both directions, an unequal-width interface, conservation,
raw and archive replay in schemas 25–27, and altered discretization rejection.
Quantitative interface convergence and resource measurements remain open.

For the displayed rank-one tensor on a periodic `2×2×2` grid of unit
cells with `dt=1/4`, one hot leaf of density 1 shares heat with its
diagonal neighbor in the same z plane. The two translated overlaps
deliver total heat `1/2`, or `1/4` with cap `1/2`. Check reversed
gradients, full-rank and rank-deficient tensors, indefinite input
rejection, periodic coarse/fine overlap coverage, tensor and cap
checkpoint rejection, and exact raw/archive continuation before and
after a remesh. Hosted runtime and complete-call cost remain open.

An external power density of 2 on a unit-volume base cell supplies
`1/2` at `dt=1/4`. If the cell is split into eight equal leaves, its
next step supplies `1/16` per child. Check both mesh precisions, a
nonuniform base profile, partition conservation, combined Joule heat
and diffusion, rollback, and raw/archive replay before and after remesh.
For the pulse, check a step crossing multiple knots, zero exposure at
both exterior intervals, source-clock rounding, and rejection of altered
times or gains on restore.

`test/test_adaptive_yee_heat_subcycling.jl` compares level-local substeps
with an exact two-level dense oracle and with repeated single passes.
Hosted acceptance of these tests and of model-level replay for schemas
45–47 is pending.
