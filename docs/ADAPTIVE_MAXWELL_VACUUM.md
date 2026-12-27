# Adaptive Yee vacuum Maxwell

`AdaptiveMaxwellVacuum(topology; c=1, permittivity=nothing, permeability=nothing, metric=:standard)`
evolves a source-free, synchronized 3D electromagnetic field on a fixed
[adaptive Yee topology](ADAPTIVE_YEE_TOPOLOGY.md). Electric values are
positive-axis edge integrals and magnetic values are positive-axis face
fluxes. Reference permittivity is 1 and reference permeability is `1/c²`.
Each axis is either periodic or a homogeneous perfectly conducting (PEC) wall
with zero tangential E and zero normal B. The model owns a detached copy of
the topology; treat its geometry as read-only.

```julia
using HybridPlasmaPIC

mesh = CartesianAMRHierarchy((4, 4, 4), (1.0, 1.0, 1.0), ((0, (2, 2, 2)),);
                             periodic=(true, false, true))
topology = AdaptiveYeeTopology(mesh)
model = AdaptiveMaxwellVacuum(topology)
reference = YeeGrid((8, 8, 8), mesh.L; boundaries=(:periodic, :pec, :periodic))
cochains = adaptive_yee_restrict(topology, reference, YeeFields(reference))
init!(model, cochains.electric, cochains.magnetic)
step_maxwell!(model, 0.25 * maxwell_cfl(model))
budget = adaptive_maxwell_diagnostics(model)
```

## Metric and constraints

For scalar media each leaf builds a positive electric and magnetic Hodge.
For either cochain degree, `R` maps a constant vector to the leaf's oriented
integrals and a positive diagonal weight `D` apportions the leaf volume among
its actual edge segments or face tiles, with `Rᵀ D R = V I`. Consistent dual
rows `Q` satisfy `Rᵀ Q = V I`. With `P = I - R Qᵀ/V`, the local Hodge is

```text
M = Q Qᵀ/V + Pᵀ D P
```

which is positive and reduces to `D` when `Q = D R`.

With incidence maps `G`, `C` and `D_cell`, the evolution is

```text
Ḃ = -C E,    Ė = c² M_E⁻¹ Cᵀ M_B B
```

The electric inverse uses the free-edge block. When that block is not diagonal,
it is solved exactly by p-adic lifting from one sparse factor modulo a prime,
and the original rational rows are checked. In exact arithmetic the
update preserves `D_cell B` and bulk Gauss `-Gᵀ M_E E`. Diagnostics report PEC
wall charge, magnetic flux through periodic cuts, and the electric pairing
with each constant direction the boundary mask admits.

### Matching moments at a slab interface

Use `AdaptiveMaxwellVacuum(topology; metric=:slab_moments)` for the
alternative scalar metric. It requires local numbering. The default
`:standard` retains the earlier discretization. Both the standalone vacuum
solver and [fixed-topology CPU multirate solver](#constant-magnetic-intensity-on-refined-parents)
accept the option. Its [measurements](../benchmark/measurements/adaptive_metric_2026_12_27/README.md)
include a transverse wave crossing a planar 2:1 interface and the
refined-corner cavity check. They leave oblique transmission, general
material jumps and deeper hierarchies unqualified.

The electric constant-field rows use the four tiles of each split face.
Each corner sends 3/32 of the parent face area to each adjacent midpoint,
and each midpoint sends 2/32 to the centre. The resulting normal loads at
corners, midpoints and centre are 1/16, 1/8 and 1/4 of the area. Tangential
circulations leave this trace unchanged. In the direction of an edge they
subtract 1/8 of the corresponding cross section from a boundary segment
and add 1/4 on an interior segment. If only one axis has split faces,
the electric reference diagonal is the along-edge component of this
row divided by the edge length. A leaf with intersecting split faces
uses the positive tile weights because the shared edge would otherwise
have zero weight.

For both forms replace the residual term in the metric by
`α Pᵀ D P`, where `D` denotes the unscaled reference diagonal.
For a leaf of width h, let H and hₘ be the largest and smallest occupied
widths in the same direction. Dyadic refinement gives the same ratios
on all axes. The scale is positive and equals one on a uniform mesh.

    α = (1 + (H/h)² + (hₘ/h)²)/3

For a transverse field constant across the slab, the one-dimensional
electric endpoint matrix on an interval of length h has diagonal
`h(1+α)/4` and off-diagonal `h(1−α)/4` per unit transverse area.
At a vertex with adjacent widths L and R, take x relative to the vertex.
For Bz = x²/2 the difference of the two cell averages is
`(L²−R²)/6`. The electric load for Ey′ = −x is
`((1−α_L)L²−(1−α_R)R²)/4`. They agree because `(3α−1)h²` is constant
across levels. This identity concerns a uniform medium. The paired
electric and magnetic scales also keep the leading axial squared-frequency
dispersion coefficient `(3α−2)h² = H² + hₘ² − h²` between hₘ² and H².

For the CFL estimate write D′ = αD. The leaf energy dominates
`D′/(1+α)` by the weighted triangle inequality. With
`γ = Σᵢ |Qᵢ|²/(V D′ᵢ)`, the projection energy is at most γ times
the D′ energy. Bounding the residual by the sum of twice the two
squared norms gives the magnetic upper factor `2 + (1 + 2α)γ`.
The electric solve can couple more edges than the standard metric.

## Permittivity and permeability

`permittivity` and `permeability` are relative coefficients. Each accepts a
positive finite scalar, a diagonal triple `(x, y, z)`, or a vector of either
in `topology.addresses` order, as integers, rationals, Float32 or Float64.
Omitted or all-unit profiles use the reference medium; a triple with equal
components equals its scalar.

```julia
epsilon = [level == 0 ? 1 : 3 for (level, _) in topology.addresses]
dielectric = AdaptiveMaxwellVacuum(topology; permittivity=epsilon, permeability=2)
```

With scalar profiles the electric Hodge of each leaf is weighted by `εᵣ` and
the magnetic one by `1/μᵣ`. If either profile has unequal diagonal components
on any leaf, both forms switch to Whitney (electric) and Raviart–Thomas
(magnetic) reconstructions on the conforming fan tetrahedra. On each
tetrahedron, affine components with vertex values `F_a` and `G_a` pair as

```text
V/20 * (sum(F_a)*sum(G_a) + sum(F_a*G_a))
```

weighted by the diagonal permittivity (electric) or reciprocal permeability
(magnetic) ([constitutive Hodge formulation, equations 4–10](https://arxiv.org/pdf/1409.0854#page=3)).
Bulk Gauss uses the displacement `M_E E`, so polarization is included; a
constant E can have displacement divergence at a permittivity jump.
Diagnostics include `constitutive.permittivity` and
`constitutive.permeability` when either is active (`nothing` means unit).

## Time step and restart

A step is magnetic half-kick, electric drift, magnetic half-kick. The first
positive `dt` is fixed for the run and must be strictly below
`maxwell_cfl(model)`, a rounded-down bound from `h ω < 2` using curl row sums
and positive comparison bounds for each Hodge. For uniform scalar media the
squared-frequency bound scales as `1/(εᵣ μᵣ)`.

Each step preserves the modified energy

```text
(Eᵀ M_E E + c² Bᵀ M_B B)/2 - h² c² (C E)ᵀ M_B (C E)/8
```

exactly before rounding both fields once. Diagnostics report physical
energies, the represented modified energy and the signed rounding work. A
failed step leaves fields and clock unchanged. Use `init!` to replace fields
and reset the phase.

`save_checkpoint(path, model)` / `load_checkpoint!(model, path)` and
`archive_run(path, model)` / `load_archive!(model, path)` store fields, the
fixed-step clock and last rounding work. Restore requires matching leaf
addresses, lengths, periodic mask, `c`, precision and constitutive profiles.
The field policy also binds the [local geometry](ADAPTIVE_YEE_TOPOLOGY.md#geometry-and-restart).
For a field policy ending in `_v1`, build the target from
`AdaptiveYeeTopology(mesh; legacy_numbering=true)`.
For `_v2`, use local numbering and the default metric. For the two
`_v3` scalar policies, construct the target with local numbering and
`metric=:slab_moments`. A metric mismatch rejects the load before
changing the fields. The schema numbers below are unchanged.

| Schema | Medium |
|---|---|
| 1 | Reference (unit) medium |
| 2 | Scalar constitutive profiles |
| 3 | Diagonal fan forms |

## Scope

Storage is CPU Float32 or Float64 with nearest rounding and gradual
underflow. This model has no `regrid!`; for regridding on fixed material
regions use [charge-conserving adaptive Maxwell](ADAPTIVE_MAXWELL_SOURCED.md)
or [adaptive EMPIC](ADAPTIVE_YEE_EMPIC.md). The level-dependent Maxwell
solver also supports [regridding](#regridding-level-dependent-maxwell).
Dispersive media and distributed
or GPU execution are not implemented.

`test/models/adaptive_maxwell_vacuum.jl` checks the dispersion of a cavity on
uniform and refined meshes, uniform fields, the energy of each leaf, the weak
wave equation across an interface and restarts.

## Level-dependent time stepping

`AdaptiveMaxwellMultirate` advances the same spatial Maxwell operator on a
fixed periodic or PEC topology with a prescribed macro duration. It supports
Float32 and Float64 with the same scalar and Cartesian diagonal media as
`AdaptiveMaxwellVacuum`. Initialize it with synchronized oriented electric
edge integrals and magnetic face fluxes.

```julia
model = AdaptiveMaxwellMultirate(topology; dt=macro_dt, c, permittivity, permeability)
init!(model, electric_edge_integrals, magnetic_face_fluxes)
step_maxwell!(model)
report = adaptive_maxwell_diagnostics(model)
```

In the default `split=:leaf` the magnetic Hodge is the sum of its physical
leaf contributions. Leaves
at level `ℓ` use kick interval `macro_dt / 2^(ℓ - ℓ_min)`. Each kick adds the
adjoint curl of that level's magnetic Hodge action to the electric
displacement. Recursively nested half kicks bracket exact constitutive
solves and Faraday drifts at the finest interval. Coarse levels therefore
avoid evaluating their magnetic force on every fine tick. The electric
constitutive solve and Faraday drift still cover the whole mesh. At a single
level the map becomes electric half kick, magnetic drift and electric half
kick. The symmetric composition is second order in time for the fixed
spatial operator. The kicks of the separate levels cancel only together, so
a uniform magnetic field on a refined mesh changes the electric field by an
error of this order. A single-level mesh keeps such a field exactly.

With [alternating refined slabs](../benchmark/measurements/adaptive_translation_2026_12_27/README.md#joint-refinement-still-fails-a-stationary-field-check),
halving the duration at fixed mesh reduced the field error by a factor
of four. At a fixed ratio of macro duration to base cell width of 1/32,
the first-step error stayed constant and the error at time 1/32 grew
over six periodic tile scales. The fixed-mesh time order therefore gives
no guarantee of joint convergence on this family.

The constructor checks the maximum number of fine intervals, exact
representability of the fine duration, the global CFL bound at that duration,
and each level's conservative kick bound. Convergence and stability of the
combined split, including resonances, require separate numerical
qualification. The clock adds the represented finest interval; diagnostics
report both finest-step and macro-step counts.

Each kick uses the same coarse–fine face incidences as the full adjoint curl.
Each drift uses the full curl. The completed candidate preserves bulk electric
Gauss quantities and magnetic divergence exactly. Endpoints round once to
field precision. Diagnostics return detached fields, stored Gauss quantities
and the signed physical-energy change from the split and from endpoint
rounding separately. The work ledger closes on represented physical energy.

Raw checkpoints and run archives use a dedicated schema 1. Restore matches
mesh, medium, macro duration and occupied level schedule, then replays the
latest macro interval against its stored endpoints and work. The existing
single-rate schemas continue to use their own integration policy. The
remaining acceptance cases cover uniform-mode order, coarse–fine wave
transmission, sensitive split resonances, long runs, rollback, restart and
cost at matched error.

With `sourced=true`, initialize with `init!(model, electric, magnetic, charge)`
or use `init!(model, charge; magnetic)` to solve for the curl-free Gauss
field. Advance with `step_maxwell!(model, current)` where `current` is an
[`AdaptiveYeeCurrent`](ADAPTIVE_MAXWELL_SOURCED.md) on the same topology. The
current supplies an integrated edge impulse and exact starting and ending
nodal charge. The step uses two equal half impulses around the multirate
vacuum map, corresponding to one macro-averaged current. Each impulse records
its exact signed work using the electric field midpoint of that kick. Its
work is positive when the current removes field energy. Diagnostics record
this separately from splitting and rounding. Bulk electric Gauss defects
carry through the exact update, and the endpoint conversion can round them.
For runs on one topology, sourced schema 2 replays the latest impulse and
checks its work and endpoint fields. Adaptive EMPIC recomputes its particle
currents on each fine interval. Ohmic materials use the single-rate field
method. [Adaptive EMPIC](ADAPTIVE_YEE_EMPIC.md#dyadic-maxwell-evolution-with-fine-clock-particles)

### Constant magnetic intensity on refined parents

For scalar media on a fixed, locally numbered mesh, use

```julia
model = AdaptiveMaxwellMultirate(topology; dt=macro_dt,
                                 split=:parent_moments, metric=:slab_moments)
```

The split and metric are independent. The split preserves a stationary
uniform magnetic field in vacuum across refinement levels. The metric
[matches spatial moments](#matching-moments-at-a-slab-interface) for a
transverse wave crossing a planar slab. Both keep the prescribed-current,
partition and pending-stage interfaces. Selecting either option disables
regridding, including restore of a remeshed history. The original defaults
are `split=:leaf` and `metric=:standard`. CUDA and live-particle solvers
retain their own integration policies.

For a refined parent A, use the magnetic inner product on the direct sum
of its descendant leaves. Let Rᵢ give the face fluxes of a constant vector
on leaf i. Write Mᵢ for its magnetic form including the reciprocal relative
permeability, and Kᵢ = μᵢ Rᵢ. The three columns of Kᵢ describe constant
magnetic intensity in units that omit the common factor c². For the
parent, with face rows assembled by physical face index, set

```text
U_A = Σᵢ Mᵢ Kᵢ                 G_A = Σᵢ Kᵢᵀ Mᵢ Kᵢ = (Σᵢ μᵢ Vᵢ) I
P_A = U_A G_A⁻¹ U_Aᵀ
```

The parent receives the projected magnetic energy c² Bᵀ P_A B / 2.
At each level take the forms of its actual leaves, add the P_A of its
refined cells and subtract the projections already assigned to the
preceding occupied level. Adjacent transfers cancel in the sum. The
subtracted space of constant intensities lies inside the space retained
at the finer level, so each difference is positive semidefinite. For
constant H with compatible normal fluxes, each finer difference gives
zero load. The coarsest level gives the full adjoint curl, which vanishes
for a stationary field. The argument applies to exactly represented
cochains satisfying the boundary conditions. In particular a tangential
B jump can be stationary when the permeability changes. The argument
does not establish stationarity for nonuniform magnetic intensity.

Each kick applies the transferred rows through the same free-edge
adjoint curl. Parent rows run once before any parallel leaf work.
The diagnostics for group costs and halos describe the leaf partition
alone. The level-frequency check bounds each added column by the
absolute row sums of its curl outer product, divided by the electric
lower diagonal and the corresponding Gram weight. It keeps the smaller
of this augmented bound and the bound for the full form. These are
per-level checks. Stability of the composed split over long runs
requires separate qualification.

The outer checkpoint policy distinguishes the two splits, including
the prescribed-current variant. The inner field policy distinguishes
the two metrics. The synchronized and pending schema numbers stay the
same. Use the same split and metric when constructing a restore target.
See the [stationary, wave, restart and cost controls](../benchmark/measurements/adaptive_multirate_moments_2026_12_27/README.md).

### Regridding level-dependent Maxwell

Use `regrid!(model, mesh)` on `AdaptiveMaxwellMultirate` at a
completed macro boundary. The replacement is a canonical balanced dyadic
hierarchy on the same base domain, with the same periodic or PEC axes.
Refinement and coarsening can change the number of fine intervals. The
configured macro duration stays fixed, and the new schedule must satisfy its
exact represented cadence, finest CFL and each level's kick bound. The
accepted macro count, accumulated finest count and represented time are
preserved. Future time additions use the new finest interval.

Whitney/RT transfer checks electric curl, magnetic divergence and periodic
magnetic seam fluxes before rounding. The nodal transfer preserves PEC wall
strata. A source-free model transfers the old represented electric Gauss
cochain. A model with `sourced=true` transfers its prescribed charge. A
curl-free correction enforces the transferred bulk Gauss constraint before
publication rounding. A proposed mesh must preserve the original constitutive
regions. Coarsening across distinct material values or moving nodal charge
across a PEC stratum rejects the operation.

Diagnostics add `regrid_count`, `mesh_work` and `last_regrid`. The last
record reports physical field energies before transfer, after transfer,
after Gauss correction and after rounding, plus the accepted clock and new
finest cadence. Cumulative mesh work stays separate from Maxwell splitting
and evolution rounding. `last_work` reports the most recent macro step on
the active hierarchy and clears when a regrid commits.

Schema 3 stores the originating hierarchy and medium, the accepted retiming
calendar and the opening fields of the latest regrid. Restore starts from a
model with matching origin and macro duration, reconstructs the schedule
history and replays the latest transfer. If the active mesh has advanced,
restore also replays its latest macro step. If that step was the first of
the run, replay checks splitting and rounding work separately. Earlier
regrids contribute only mesh work. At a regrid boundary the regenerated
target fields must match the saved fields.

Prescribed-current runs preserve `last_current_work` and `total_current_work`
at the regrid boundary. The old edge impulse belongs to its original
topology. Build the next `AdaptiveYeeCurrent` on the destination topology
using the transported charge reported by diagnostics. Schema 4 replays the
latest source macro before the regrid, every consecutive transfer at that
boundary, and the latest macro on the active hierarchy when present. Its
checks bind the transported charge and current work as well as the fields.
Raw checkpoints and archives use the same replay. Wave transmission,
changing-level stability, and cost over long runs require qualification.

### Shared-memory adaptive ownership

```julia
model = AdaptiveMaxwellMultirate(topology; dt=macro_dt, sourced=true, partitions=4)
init!(model, charge; magnetic)
step_maxwell!(model, current)
repartition_maxwell!(model, 6; leaf_costs=local_cost)
owners = adaptive_maxwell_diagnostics(model).partition
```

The optional layout splits the canonical spatial leaf order into work
groups. The default weight is the size of the electric and magnetic
Hodge stencils, including the local matrix size for a fan Hodge.
`leaf_costs` supplies additional finite nonnegative weights in canonical
leaf order. The planner balances cumulative work estimates at group
boundaries. On meshes smaller than the requested count it uses one
group per leaf. Julia schedules groups across its existing CPU threads.

Each leaf has one Hodge work owner. A group accumulates its leaf
contributions in its own exact support buffer, including coarse–fine
overlap. One group owns each resulting electric edge, magnetic face
and charge node. The owner gathers partial contributions and is the
sole writer of that row during the stage. The magnetic kick at each
level visits that level's magnetic support and the incident electric
edges. The electric constitutive operator, Faraday step, external
current kick and nodal incidence use the same row ownership. For non-lumped
media the constitutive solve uses the same exact mass matrix blocks as
the serial solver. Inter-group reads use shared cochain storage, with stage
barriers before those values are changed. Diagnostics report the
number of owned leaves and cochains and the read halo sizes by group.

`repartition_maxwell!` changes the work layout at a completed macro
boundary. It checks the original Hodge and Gauss rows alongside the
represented field energy before publishing the new layout. The canonical electric,
magnetic and source cochains keep their exact values and the physical
clock continues. On a compatible `regrid!`, Whitney/RT transfer and
bulk Gauss correction move the fields and prescribed charge to the
new mesh. The destination rebuilds its Hodge work weights. User costs
transfer proportionally to physical leaf overlap and preserve their
exact original sum.

Partitioned raw checkpoints and archives use schemas 9–12, corresponding
to schemas 1–4 plus the requested count, explicit costs and active
leaf grouping. Restore reconstructs ownership and halos from the
admitted mesh, checks the grouping and replays the latest active macro
through the rebuilt plan. Retimed checkpoints use the same physical
field, charge and work transfer replay. An unpartitioned checkpoint
restores the serial work path.

This path runs in one shared-memory CPU process. Independent mixed-level
serial/partitioned comparisons, work and restart checks, thread scaling
and memory measurements remain open. MPI and device ownership, and
partitioned live-particle and Hall evolution, remain separate work.

## Restart between finest intervals

CPU `AdaptiveMaxwellMultirate` can retain a partially completed macro.
For a hierarchy with at least two finest intervals per macro, use

```julia
advance_maxwell_subcycles!(model, 1)
save_checkpoint("pending.chk", model)
load_checkpoint!(restored, "pending.chk")
phase = adaptive_maxwell_diagnostics(restored).pending
advance_maxwell_subcycles!(restored, phase.remaining)
```

A sourced model accepts an `AdaptiveYeeCurrent` as the third argument on the
first call only. The pending phase stores the current transition, first
half-current work, displacement, magnetic flux and number of completed
finest intervals. Each level applies its opening half kick before the first
drift in its interval and its closing half kick after the last drift.
Adjacent halves share the same magnetic input, so exact addition recovers
the full kick in an uninterrupted split.

Diagnostics keep the synchronized opening fields and time until the last
interval commits. While pending, `pending.completed` and `pending.remaining`
give the cursor. A failed call preserves the last accepted cursor.
`discard_maxwell_subcycles!(model)` drops the private stages and retains
the opening state. Finish or discard the pending macro before reinitializing,
repartitioning, regridding or using ordinary whole-macro stepping.

Pending raw and archive schemas add 16 to the synchronized schema, including
partitioned and remeshed runs. Restore checks the completed history on a
detached hierarchy and replays the exact prefix before publication.
A synchronized save retains its original format.
`test/models/adaptive_maxwell_multirate.jl` compares interrupted and whole
steps, and checks the order in time, new meshes, raw and archive restarts and
the rejection of altered records.
The [CUDA multirate solver](CUDA_ADAPTIVE_MAXWELL.md) saves at synchronized
boundaries only.
