# Adaptive Yee vacuum Maxwell

`AdaptiveMaxwellVacuum(topology; c=1, permittivity=nothing, permeability=nothing)`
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

The electric inverse uses the free-edge block, solved by exact rational
conjugate gradients when that block is not diagonal. In exact arithmetic the
update preserves `D_cell B` and bulk Gauss `-Gᵀ M_E E`. Diagnostics report PEC
wall charge, magnetic flux through periodic cuts, and the electric pairing
with each constant direction the boundary mask admits.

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
or GPU execution are not implemented. There are no dedicated tests for this
model in `test/`.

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

The magnetic Hodge is the sum of its physical leaf contributions. Leaves
at level `ℓ` use kick interval `macro_dt / 2^(ℓ - ℓ_min)`. Each kick adds the
adjoint curl of that level's magnetic Hodge action to the electric
displacement. Recursively nested half kicks bracket exact constitutive
solves and Faraday drifts at the finest interval. Coarse levels therefore
avoid evaluating their magnetic force on every fine tick. The electric
constitutive solve and Faraday drift still cover the whole mesh. At a single
level the map becomes electric half kick, magnetic drift and electric half
kick. The symmetric composition is second order in time for the fixed
spatial operator.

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
restore also replays its latest macro step. When the checkpoint is at the
regrid boundary, the regenerated target fields must match the saved fields.

Prescribed-current runs preserve `last_current_work` and `total_current_work`
at the regrid boundary. The old edge impulse belongs to its original
topology. Build the next `AdaptiveYeeCurrent` on the destination topology
using the transported charge reported by diagnostics. Schema 4 replays the
latest source macro before the regrid, every consecutive transfer at that
boundary, and the latest macro on the active hierarchy when present. Its
checks bind the transported charge and current work as well as the fields.
Raw checkpoints and archives use the same replay. Wave transmission,
changing-level stability, and cost over long runs require qualification.
