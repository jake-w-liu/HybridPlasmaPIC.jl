# Charge-conserving adaptive Maxwell

`AdaptiveMaxwellSourced` evolves on a 3D adaptive Yee topology with the
same positive field Hodge as [adaptive vacuum Maxwell](ADAPTIVE_MAXWELL_VACUUM.md).
The model owns the synchronized electric edge integrals, magnetic face
fluxes and extensive free nodal charge. It accepts the same leaf
[permittivity and permeability profiles](ADAPTIVE_MAXWELL_VACUUM.md#permittivity-and-permeability).
Polarization enters the displacement Hodge and the prescribed and Ohmic
currents carry the free charge. Source data are current impulses integrated over
one field step. Supply `AdaptiveYeeCurrent(topology, q_before, q_after, impulse)`
to `step_maxwell!(model, h, current)`. The model checks the supplied starting
charge and the exact identity `q_after - q_before = Gᵀ impulse` on every node.
Calling the step without a current keeps the prescribed charge fixed.

`init!(model, electric, magnetic, charge)` starts a fresh phase. The specified
bulk Gauss discrepancy remains visible, and fully periodic topology requires
exact total neutrality. To initialize from deposited charge,
`init!(model, charge; magnetic=nothing)` solves the original bulk Gauss equation
for the curl-free electric field. PEC potential is zero. A torus pins one
potential and still checks that row's charge balance. Field publication rounds
once and diagnostics report any resulting represented discrepancy.

The homogeneous PEC wall constrains tangential E and
normal B. Nodal source charge on a wall remains part of the continuity ledger.
Induced conductor charge is reported separately. Impulses on constrained wall
edges are accounted for by continuity, while the reciprocal Ampère step and
field work use the free electric edge block.

The electric drift subtracts the edge impulse from the dual Ampère load.
Before rounding, the step checks that bulk electric Gauss changes by exactly
the charge change. The prescribed current contributes
`-(E_before + E_after)ᵀ impulse / 2` to the field's modified-energy change. Diagnostics report signed work into the
prescribed current, publication roundoff work, represented fields and the
bulk Gauss discrepancy. Fixed-step stability uses the weighted,
source-free Maxwell bound for the configured medium.

The sourced checkpoint and archive kind stores the complete synchronized
field record, nodal charge, and last current work. Fixed-topology
records require matching topology, speed, precision and constitutive profiles
and validate the fixed clock before publication. The nested field record uses
schema 2 for active scalar material and schema 3 for diagonal fan forms.
Regridded states use
the [mesh replay policy](#remesh-a-completed-state). The caller supplies
subsequent source impulses.

## Ohmic material regions

Pass `conductivity` to `AdaptiveMaxwellSourced` as a finite nonnegative
scalar or as a vector in the topology's canonical `addresses` order. A
scalar applies to every leaf. A vector can model a layer or an interior
region by assigning nonzero conductivity to the relevant leaves. The model
owns a detached profile. Diagonal fan media require zero conductivity
because the Ohmic solver uses the scalar geometric electric Hodge. An
all-zero conductivity leaves the usual single-step and grouped source record
policies in effect.

Each leaf contributes its geometric electric Hodge block `Hₑ,ℓ` to the
conductivity form `Hσ = Σℓ σℓ Hₑ,ℓ`. Conductivity is in the reference units
of the current law `J = σ E`. It scales the geometric form independently
of the relative permittivity. Both magnetic half-kicks use the original
curl.
The electric step solves the free edge rows of

```text
M_E (e_after - e_before) = h*c²*Cᵀ*M_B*b_half - I_prescribed - I_ohmic
I_ohmic                  = h*Hσ*(e_before + e_after)/2
```

The solve is exact on the represented inputs before the final field rounding.
It checks the original Ampère rows and the modified-energy balance. The
material dissipates the nonnegative work
`I_ohmicᵀ*(e_before + e_after)/2`. The weighted Maxwell CFL applies.
For a constant periodic field and uniform coefficients, the electric
amplification factor before rounding is `(εᵣ-h*σ/2)/(εᵣ+h*σ/2)`.

The Ohmic impulse carries material charge through the same nodal incidence
as a prescribed current. Its all-node charge change is exactly
`Gᵀ I_ohmic`. Material charge starts at zero under either `init!` entry point
and retains zero net charge. The prescribed current continues to start from
the model's preceding prescribed charge. Diagnostics distinguish
`prescribed_charge` and `material_charge`, and `charge` is their total.
Bulk Gauss uses the total. `last_current_work` includes both currents.
`last_prescribed_work` and `last_joule_work` give the two contributions.
Grouped intervals apply the constitutive update in each interval and expose
`subcycle_joule_work` for the group.

The fixed-topology source record uses schema 3 when conductivity is active.
The latest preceding fields, Ohmic charge and prescribed impulse replay the
exact material step and validate its ending fields, charge and work. A grouped
record also retains each interval's Joule work.

## Remesh a completed state

Call `regrid!(model, mesh)` with a balanced 3D dyadic hierarchy on the same
base grid, box and PEC or periodic axes. Refined leaves inherit their
material coefficients. A new leaf covering multiple old leaves is admitted
when their intersecting regions have exactly equal permittivity,
permeability and conductivity, including every diagonal component. A mesh change can therefore refine a material
interface or coarsen inside a uniform region. The existing positive timestep
must fit the new material-weighted CFL.

Prescribed and Ohmic charges transfer separately. Common vertices keep their
charge at the same point. A disappearing vertex uses the same nonnegative
nodal shape weights as a prescribed particle at that point. Every nonzero
charge must map within its PEC face, edge or corner stratum, or within the
bulk. A change that would redistribute free charge between these strata
rejects before publication. Both charge totals remain exact.

Whitney edge and Raviart–Thomas face integration transfer E and B.
The candidate verifies the curl, magnetic divergence and periodic seam flux
of the exact transfer. A gradient with zero PEC wall potential corrects
bulk Gauss against total free charge using the new permittivity-weighted
Hodge. The correction preserves curl. The model then rounds both fields
once and reports the new represented Gauss discrepancy.

`adaptive_maxwell_diagnostics(model)` reports `regrid_count`, cumulative
`mesh_work`, and `last_regrid`, including exact field energies before transfer,
after transfer, after Gauss correction and after publication. The clock and
last physical current, roundoff and Joule work retain their step phase.
Subsequent source impulses use the new topology and its transferred
prescribed charge.

Schema 4 wraps the latest physical checkpoint and the canonical mesh changes
since that step. Saving immediately after one or several regrids preserves
the earlier topology for exact replay of the Ohmic step and its grouped work.
Restore checks the original material regions against its destination model
and replays the recorded mesh changes before publication. A successful
physical step releases that replay chain and retains the cumulative mesh
work and latest regrid report.

Adaptive EMPIC also uses the permittivity, permeability and Ohmic
conductivity Hodge with live particles. Its schema 13 replays the midpoint
Joule update and any subsequent material-preserving regrids. Automatic
refinement for this prescribed source path, per-leaf timesteps, and
independent interface, damping, mesh continuation and resource
qualification remain open.
[Ohmic material in EMPIC](ADAPTIVE_YEE_EMPIC.md#ohmic-material).

## Deposit prescribed particle paths

`AdaptiveYeeCoupling(mesh)` uses the canonical balanced Cartesian hierarchy.
It splits each actual face tile about its face center and cones those
triangles to the leaf center. The shared face trace continues across a
coarse/fine interface and through periodic cuts. Nonnegative barycentric
weights distribute endpoint charge among the actual nodes. The tile center
uses the tile's four corners and the leaf center uses the leaf's eight.

`adaptive_yee_deposit_current` integrates the Whitney edge shape along each
straight trajectory. It splits a periodic lift at each crossed cut and
clips the remaining segments to the tetrahedra. Oriented chains lift each
virtual edge back to physical edges. A shared face chain distributes the
tile's circulation among the fan triangles by area. The constructor checks
each virtual edge chain against the corresponding nodal endpoint weights. This gives exact
continuity at wall nodes, hanging nodes and periodic seams. A stationary
nodal background can be supplied at both endpoints.

`adaptive_yee_gather_electric(coupling, e, point)` evaluates the same
interpolating edge field at a point.
`adaptive_yee_gather_electric(coupling, e, path)` takes an
`AdaptiveYeeTrajectory` and returns the exact Cartesian electric field
averaged along its straight path. It uses the unwrapped periodic
displacement `Δx = map(-, path.finish, path.start)`. On each piece of the
deposition traversal, the Whitney field is affine. The midpoint value
therefore gives the exact average on that piece, weighted by its fraction
of the original path. The path traversal selects a single trace when a
piece lies on a shared tetrahedron or coarse/fine face. The tangential
field agrees across that face, while the Cartesian average can include
the selected normal trace. A stationary path uses the canonical point
gather, including its trace convention at an interface.

For the piece's endpoint barycentric weights `a` and `b`,
the midpoint Whitney factor of virtual edge `(i, j)` dotted with the
piece displacement is `a[i]*b[j] - a[j]*b[i]`. The gather checks its
averaged field against the exact contraction of these deposition weights
with the same lifted edge cochains during the same traversal. It checks
`Δx · E_avg` even when the trajectory has zero macrocharge. For any
macrocharge `q`, the result obeys `q * (Δx · E_avg) = eᵀ impulse` for the
same path's deposited impulse. A stationary path gives zero work. The
average is compatible with the field step's midpoint-cochain work.

`adaptive_yee_gather_magnetic` uses a Raviart–Thomas reconstruction on the
same fan. It shares normal flux across face tiles, commutes with the lifted
electric curl, and distributes each leaf's divergence by tetrahedron volume.
Pass an `AdaptiveYeeTrajectory` to integrate the magnetic field at the same
piece midpoints and with the same original path fractions as the electric
gather. A path tangent to a shared face uses the selected magnetic trace
for its Cartesian average. The normal component is shared across the face.
Grounded particle coordinates
must remain strictly inside the box. The periodic start is canonical, and
each periodic endpoint is specified in the lifted real coordinate. This mode
advances the field from prescribed paths. [Adaptive Yee EMPIC](ADAPTIVE_YEE_EMPIC.md)
generates those paths from its own synchronized particles and fields.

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

The path and field identities have source-level review. Runtime, convergence
and measured resource costs still require qualification. Orbit checks should
compare a direct affine-field integral and a separately assembled impulse,
exercise nonuniform intersections, signed periodic windings, exact shared-face
traces and stationary paths, and verify rejection of invalid endpoints.

## Prescribed periodic ion orbit

`HybridPlasmaPIC.adaptive_yee_ion_orbit(coupling, electric, magnetic,
position, velocity, charge, mass, dt; position_atol, velocity_atol,
max_iterations)` advances one nonrelativistic ion in supplied fields on
a fully periodic adaptive mesh. Supply its canonical position, velocity,
macrocharge and positive macromass in the mesh precision, Float32 or
Float64. The electric input uses edge integrals and the magnetic input uses
face fluxes. Position and velocity tolerances are finite, nonnegative
absolute limits, in length and speed units respectively. The duration
must be finite and nonnegative. A positive duration must remain finite and
positive at the mesh precision. The iteration limit is a positive integer
less than `typemax(Int)`, leaving room to reevaluate the accepted trial.

Let `h` denote the represented duration and `v̄` the exact mean of the
stored endpoint velocities. The first Picard trial uses the initial
velocity. For each trial, the ideal drift is `h v̄`. The periodic lift
rounds the endpoint to its canonical stored position and tracks its signed
integer winding, including a carry when the rounded coordinate reaches the
period. The actual displacement `Δx` comes from the returned lifted
trajectory. Both fields are averaged on this same path in one traversal.
The next trial uses the canonical Boris velocity rotation with those fixed
fields and the exact stored charge-to-mass ratio, then rounds the velocity
to the mesh precision.

Acceptance recomputes both infinity-norm residuals from the stored
candidate. Write `Δv` for its velocity change and `E_avg`, `B_avg` for the
average fields:

```text
r_v = Δv - h (q/m) (E_avg + v̄ × B_avg)
r_x = h v̄ - Δx
ΔK  = K_after - K_before
W_e = q Δx · E_avg
ΔK  = W_e + m v̄ · r_v + q E_avg · r_x
```

The two residual work terms are signed and use the same energy units as
the kinetic change. The routine computes the endpoint kinetic energies
directly and takes `W_e` from the exact contraction with the path deposition
weights. It checks the energy equality exactly. Because `v̄ · (v̄ × B_avg) = 0`,
the magnetic force supplies no kinetic work. The returned trajectory can
be passed to `adaptive_yee_deposit_current`.

The result includes the stored `position` and `velocity`, exact lifted
`trajectory`, signed `winding`, both field averages and the signed
work and residual receipt. Zero duration returns the original stored
state and zero work, with zero evaluations and both field averages set
to `nothing`. Overflow, stagnation above tolerance or exhaustion of the
iteration budget rejects the call. The inputs remain untouched on success
and failure.

Hosted qualification remains pending. Compare a uniform electric and
magnetic case against the analytic velocity midpoint, then check the work
against an independently deposited impulse on a winding path through a
refined mesh. Exercise both precisions, rounded seam carries, stationary
and zero-duration paths, finite nonzero drift and velocity residual work,
and rejection on invalid geometry, overflow, stagnation or iteration limits.

## Global source substeps

Pass an ordered vector of at least two integrated currents to
`step_maxwell!(model, dt, currents)`. Each entry owns the actual path over one
equal fast interval. For example, with two successive path collections
`paths_first` and `paths_second` whose endpoint charges agree, use

```julia
currents = [adaptive_yee_deposit_current(coupling, paths_first),
            adaptive_yee_deposit_current(coupling, paths_second)]
step_maxwell!(model, 2h, currents)
```

The represented `dt` must divide exactly into positive representable
intervals `h` below the global Maxwell bound. After the first advance,
each interval must equal the existing fixed step, including when switching
between single steps and a batch. Each fast interval uses the previous
represented fields. It enforces all-node continuity and the exact bulk
Gauss-change and modified-energy identities with that interval's impulse.
The entire hierarchy advances on each interval. Only the final fields,
charge, clock, and receipts publish. A later invalid current rejects the
whole batch.

The public clock `time` advances by repeated represented additions of
`h`, and `step` counts the completed fast intervals. `last_dt`,
`last_current_work` and `last_roundoff_work` describe the final fast
interval. The additional `last_subcycle` report gives the batch's start,
duration, interval count, endpoint modified energies, and exact totals of
current and rounding work. Its modified-energy change equals total rounding
work minus total current work, which includes Joule work when conductivity
is active. A later successful single step clears this report.

A fixed-topology batch without conductivity writes sourced schema 2.
With conductivity active, schema 3 also stores the individual Joule receipts.
Schema 4 wraps the corresponding physical record after a regrid. Restore
checks the batch's fixed clock, duration, interval count and endpoint
modified energy. Per-leaf time steps and local interface current
reconciliation remain open.
