# Charge-conserving adaptive Maxwell

`AdaptiveMaxwellSourced(topology; c=1, conductivity=nothing, permittivity=nothing, permeability=nothing)`
evolves 3D Maxwell on an adaptive Yee topology with the same field Hodge and
[permittivity and permeability profiles](ADAPTIVE_MAXWELL_VACUUM.md#permittivity-and-permeability)
as [adaptive vacuum Maxwell](ADAPTIVE_MAXWELL_VACUUM.md). It also owns an
extensive free nodal charge, carried by prescribed and Ohmic currents.

`AdaptiveMaxwellMultirate(...; sourced=true)` accepts the same prescribed
current with level-dependent magnetic force intervals. Its `regrid!` transfers
the prescribed nodal charge and rebuilds the finest cadence at a completed
macro boundary. [Level-dependent Maxwell regridding](ADAPTIVE_MAXWELL_VACUUM.md#regridding-level-dependent-maxwell)

Sources are current impulses integrated over one field step:
`AdaptiveYeeCurrent(topology, q_before, q_after, impulse)`. Pass one to
`step_maxwell!(model, h, current)`. The model checks that `q_before` matches
its current charge and that

```text
q_after - q_before = Gᵀ impulse
```

holds exactly on every node. Without a current the prescribed charge stays
fixed.

Two entry points start a run:

- `init!(model, electric, magnetic, charge)` takes all fields; any bulk Gauss
  discrepancy stays visible in diagnostics. A fully periodic topology needs
  exact total neutrality.
- `init!(model, charge; magnetic=nothing)` solves bulk Gauss for the
  curl-free electric field: PEC potential is zero, and a torus pins one node
  and still checks that row's balance.

PEC walls constrain tangential E and normal B. Wall nodes stay in the
continuity ledger, and induced conductor charge is reported separately.

Before rounding, each step checks that bulk Gauss changes by exactly the
charge change. The prescribed current adds

```text
-(E_before + E_after)ᵀ impulse / 2
```

to the modified-energy change. Diagnostics report current work, rounding
work, fields and the bulk Gauss discrepancy. The time step must satisfy the
weighted source-free bound `maxwell_cfl(model)`.

## Ohmic material regions

`conductivity` is a finite nonnegative scalar or a vector in
`topology.addresses` order, for example nonzero only in a layer of leaves.
Diagonal fan media (unequal permittivity or permeability components) require
zero conductivity. Each leaf's geometric electric Hodge `Hₑ,ℓ` forms
`Hσ = Σℓ σℓ Hₑ,ℓ`, in units of `J = σ E`, independent of permittivity. The
electric update solves on free edges

```text
M_E (e_after - e_before) = h*c²*Cᵀ*M_B*b_half - I_prescribed - I_ohmic
I_ohmic                  = h*Hσ*(e_before + e_after)/2
```

exactly before rounding, and checks the Ampère rows and energy balance. The
material dissipates `I_ohmicᵀ*(e_before + e_after)/2 >= 0`. For a uniform
periodic constant field the amplification factor is
`(εᵣ - h*σ/2)/(εᵣ + h*σ/2)`.

The Ohmic impulse moves material charge through the same incidence, so its
nodal change is exactly `Gᵀ I_ohmic`. Material charge starts at zero and
stays net neutral. Diagnostics report `prescribed_charge`, `material_charge`
and their total `charge` (used by bulk Gauss), and split `last_current_work`
into `last_prescribed_work` and `last_joule_work`.

## Remesh a completed state

`regrid!(model, mesh)` takes a balanced 3D dyadic hierarchy with the same
base grid, box and periodic/PEC axes. Refined leaves inherit their material.
A new leaf covering several old leaves is allowed only if they have identical
permittivity, permeability and conductivity. The existing time step must fit
the new CFL bound.

- Prescribed and Ohmic charges transfer separately. Shared vertices keep
  their charge; a removed vertex distributes it with the particle nodal
  weights at that point. Charge may not move between PEC face, edge, corner
  and bulk strata. Both totals are preserved exactly.
- E and B transfer by Whitney edge and Raviart–Thomas face integration, which
  preserves curl, magnetic divergence and seam flux. A gradient correction
  with zero PEC potential restores bulk Gauss under the new Hodge.

`adaptive_maxwell_diagnostics(model)` adds `regrid_count`, cumulative
`mesh_work` and `last_regrid` (field energies before and after transfer,
after Gauss correction and after rounding). Clock and last-step work are
unchanged by a regrid.

Use `adaptive_maxwell_leaf_energy_density(model)` to inspect exact physical
field-energy density in current leaf order. It includes the local relative
permittivity and permeability and uses the same Hodge forms as evolution.

```julia
adapt!(model; refine_threshold=0.02, coarsen_threshold=0.005,
    max_level=2, buffer=1, max_leaves=4096)
```

`adapt!` refines leaves above the upper threshold and coarsens complete
sibling groups at or below the lower threshold when their materials match.
The optional buffer wraps on periodic axes. Balance closure restores 2:1
neighbor levels and the leaf cap is checked before transferring fields.
The existing fixed interval must fit the proposed mesh. Adaptation uses the
same charge, curl, work and checkpoint transaction as a manual regrid.

## Deposit prescribed particle paths

`AdaptiveYeeCoupling(mesh)` splits each face tile about its center and cones
the triangles to the leaf center, giving conforming tetrahedra across
coarse/fine interfaces and periodic cuts.
The field and its currents must share the same
[geometry convention](ADAPTIVE_YEE_TOPOLOGY.md#geometry-and-restart).
When continuing an older run, use `AdaptiveYeeCoupling(mesh; legacy_numbering=true)`
and pass `coupling.topology` to the sourced solver.

`adaptive_yee_deposit_current(coupling, paths; stationary_charge=nothing)`
integrates the Whitney edge shape along each straight
`AdaptiveYeeTrajectory(start, finish, charge)`, splitting at periodic cuts and
tetrahedra. The result is an `AdaptiveYeeCurrent` with exact continuity at
wall nodes, hanging nodes and periodic seams. `stationary_charge` adds a
fixed nodal background at both endpoints. Grounded coordinates must stay
strictly inside the box; periodic starts are canonical and finishes are
given in lifted (unwrapped) coordinates.

`adaptive_yee_gather_electric(coupling, e, point)` evaluates the edge field at
a point. Passing an `AdaptiveYeeTrajectory` instead returns the exact
path-averaged field: the Whitney field is affine on each deposition piece, so
its midpoint value, weighted by the piece's fraction of the path, is exact.
For endpoint barycentric weights `a`, `b`, the midpoint Whitney factor of
edge `(i, j)` dotted with the displacement is `a[i]*b[j] - a[j]*b[i]`. Hence,
with `Δx = finish - start`,

```text
q * (Δx · E_avg) = eᵀ impulse
```

for the same path's deposited impulse. `adaptive_yee_gather_magnetic` does the
same with a Raviart–Thomas reconstruction that commutes with the electric
curl. On a shared face, the tangential E and normal B traces agree; the
Cartesian average uses the selected side for the rest.
A path lying on a leaf face uses the positive-coordinate side of that
face, including at a periodic seam. At the upper outer wall only the
interior trace is available. The historical policy follows the earlier
leaf index order for these ties.

```julia
using HybridPlasmaPIC

mesh = CartesianAMRHierarchy((4, 4, 4), (1.0, 1.0, 1.0), ((0, (2, 2, 2)),);
                             periodic=(true, false, true))
coupling = AdaptiveYeeCoupling(mesh)
model = AdaptiveMaxwellSourced(coupling.topology)
start = (7//8, 1//2, 1//2)
reference = (3//8, 1//2, 1//2)
paths = [AdaptiveYeeTrajectory(start, (9//8, 1//2, 1//2), 1),
         AdaptiveYeeTrajectory(reference, reference, -1)]
current = adaptive_yee_deposit_current(coupling, paths)
init!(model, current.charge_before)
step_maxwell!(model, 0.25 * maxwell_cfl(model), current)
budget = adaptive_maxwell_diagnostics(model)
```

This model advances fields from prescribed paths.
[Adaptive Yee EMPIC](ADAPTIVE_YEE_EMPIC.md) generates the paths from its own
particles, including [Ohmic material](ADAPTIVE_YEE_EMPIC.md#ohmic-material).

## Prescribed periodic ion orbit

```julia
adaptive_yee_ion_orbit(coupling, electric, magnetic, position, velocity,
    charge, mass, dt; position_atol, velocity_atol, max_iterations)
```

advances one nonrelativistic ion through fixed fields on a fully periodic
mesh. Position, velocity, charge and positive mass use the mesh precision
(Float32 or Float64); `electric` is edge integrals and `magnetic` face
fluxes. Tolerances are absolute infinity-norm limits in length and speed
units; `max_iterations` is a positive integer.

Each trial drifts by `h v̄` (`v̄` the mean of the endpoint velocities),
rounds to the canonical periodic position while tracking integer winding,
averages E and B along the resulting lifted path, and applies the Boris
rotation. The second trial starts from the rotated velocity. Later trials
follow Broyden's method, because an ion that slowly crosses a jump of the
normal electric field makes repeated rotations alternate. Acceptance recomputes, with `Δv` the velocity change:

```text
r_v = Δv - h (q/m) (E_avg + v̄ × B_avg)
r_x = h v̄ - Δx
W_e = q Δx · E_avg
ΔK  = W_e + m v̄ · r_v + q E_avg · r_x
```

The energy identity is checked exactly; the magnetic force does no work.
The result holds the stored `position` and `velocity`, the lifted
`trajectory` (ready for `adaptive_yee_deposit_current`), `winding`,
`electric_average`, `magnetic_average` and a work/residual `receipt`. Zero
duration returns the input state with zero work and `nothing` averages.
Overflow, stagnation above tolerance or running out of iterations throws.
Inputs are never modified.

## Global source substeps

`step_maxwell!(model, dt, currents)` takes an ordered vector of at least two
currents, one per equal interval of `dt`:

```julia
currents = [adaptive_yee_deposit_current(coupling, paths_first),
            adaptive_yee_deposit_current(coupling, paths_second)]
step_maxwell!(model, 2h, currents)
```

`dt` must split exactly into equal intervals below the CFL bound, and each
interval must equal the run's fixed step. The whole hierarchy advances on
each interval with full continuity, Gauss and energy checks; only the final
state is published, and an invalid later current rejects the whole batch.
Conductivity is applied in every interval.

`time` advances by repeated additions of `h` and `step` counts intervals.
`last_dt`, `last_current_work` and `last_roundoff_work` describe the final
interval. `last_subcycle` reports the batch start, duration, interval count,
endpoint modified energies and total current and rounding work (its
modified-energy change equals total rounding work minus total current work);
`subcycle_joule_work` gives the batch Joule work. A later single step clears
`last_subcycle`.

## Checkpoints

`save_checkpoint(path, model)` / `load_checkpoint!(model, path)` and
`archive_run(path, model)` / `load_archive!(model, path)` store fields, nodal
charge, the fixed-step clock and last current work. Restore requires matching
topology, `c`, precision and constitutive profiles.

| Schema | Content |
|---|---|
| 1 | No conductivity, single step |
| 2 | No conductivity, grouped substeps |
| 3 | Active conductivity: replays the last Ohmic step (and per-interval Joule work) |
| 4 | Wraps the latest physical record plus all regrids since it |

The nested field record uses the [vacuum schema](ADAPTIVE_MAXWELL_VACUUM.md#time-step-and-restart)
for its medium. Schema 4 retains the sequence of regrids since the last
physical step. Before the first step that sequence must contain every
regrid. A physical step drops the sequence but keeps cumulative mesh work
and the most recent transfer report. If there was only one transfer,
restore checks mesh work against the energy change in that report.

## Scope

All field time steps are global. Call `adapt!` at a completed boundary
when the leaf energy indicator calls for refinement. CPU Float32/Float64 only.
`test/models/adaptive_maxwell_sourced.jl` checks charge, Ampère's law and work
for currents in layered, diagonal and conducting media, new meshes, the
adaptation and restarts.
