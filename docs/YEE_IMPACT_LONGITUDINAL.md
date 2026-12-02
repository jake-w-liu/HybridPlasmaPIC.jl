# Event-local longitudinal reflection

`YeeImpactLongitudinalPIC` is a distinct nonrelativistic CPU Float32/64 model.
The source implements zero contacts or one certified common contact cluster per
external step, using at most two synchronized local kick-drift-kick chunks.
Existing event, rollback/restart and concrete compiler controls pass in group 11
of the exact-main [CI run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/41813949753)
on Julia 1.12.7/1.13.3. Broader convergence and complete-step resource acceptance
remain open. The model has one longitudinal contact cluster and no sheath or charge transfer law.

```julia
state = YeeImpactLongitudinalPIC(grid;
    shape = YeeTriangularCloud(0.125),
    max_root_refinements = 128,
    normal_restitution = (0.5, 1.0))
init!(state, particles)
step!(state, particles, dt)
diagnostics = yee_impact_longitudinal_diagnostics(state, particles)
```

Use a closed 1D YeeGrid and explicitly select a fixed physical cloud half-width.
Particles may be one ParticleSet or an ordered one-based vector. The first
successful positive converted dt fixes the external step. The default root cap is
`precision(T)`; an explicit positive integer override changes only the finite
bisection budget. It is not a tolerance and does not make an inconclusive
physical certificate successful. Nearest hardware rounding, gradual underflow,
zero transverse velocities/E and all B are required. Original width/background/
left-plate Float32/64 types and bits are preserved; other real source keywords
resolve once to grid precision.

Initialization uses the existing complete original-source Gauss expression and
isolated free plates, resets histories and binds ordered particles, source values,
counts, provenance and component identities. Public completed centers must be
strict interior. Reinitialize explicitly after source/configuration changes.
Reflection acts on the cloud center while retaining particle-bound endpoint
tails. The wall receipts record momentum and dissipated kinetic energy.
The left and right coefficients in `normal_restitution` are fixed. The
constructor checks that both original coefficients are finite and in (0, 1],
then stores them in grid precision. A converted zero or loss of a requested
nonelastic coefficient to one rejects. The default pair (1, 1) is elastic.

Both walls and all quadratic branches are checked, including interior extrema.
The method completes the event-duration final electric half-kick, applies the
per-wall law `vplus = RN_T(-e*Q(vminus))` and advances the exact rational
remainder. A speed that rounds to zero cannot leave the wall and rejects.
The elastic coefficient retains the original native sign flip. Internal
durations/halves, gathers and q/m retain their original rational values through
canonical Boris. Actual constrained endpoints deposit the canonical current.
For `x_free=x+s*u`, the signed snap is `r_snap=wall-x_free`; the predictor residual
is separately `r_pred=r_snap+s*(u-u_star)`. Snap/history/source-sensitivity gates
use actual r_snap, while event-time conditioning uses r_pred. A four-ulp bound
on `|x|+|s*u|` is an explicit endpoint policy, not an unreported nudge.

The [conditional carried-error contract](BOUNDED_EVENT_COVERAGE_CONTRACT.md)
retains physical hit-time intervals, position/velocity/force uncertainty and
the signed field-invariant defect through reflection and the enlarged remainder.
A fresh zero-error tube from the numerical contact state is insufficient.
Only a just-certified selected center may privately depart its own wall; its
inward velocity must be strict, and only the departure root at zero is ignored.
Later same-wall returns and opposite/other contacts remain checked. Grazing,
terminal/public contact, unresolved ordering, a second cluster or exhausted
refinement reject the whole external candidate. These conservative gates do not
establish a general stability or entire-run initial-trajectory accuracy theorem.

`last_work` rounds the total signed source work from the actual local fields and
currents. `last_impulse` rounds the net of the two stored currents.
`last_energy_defect` rounds particle energy change plus received wall heat
minus the exact local work sum. `last_physical_energy_change` rounds the change
in live particle and field energy. `last_total_energy_defect` also includes
the wall heat in the complete energy change. Read-only energy and Gauss
diagnostics can overflow. Required step histories must fit before publication.

Per-wall counts include zero-weight tracers. A contact transfers signed momentum
`m*w*(Q(vminus)-Q(vplus))` and heat `m*w*(Q(vminus)^2-Q(vplus)^2)/2` to its wall.
The represented speed cannot grow under the rounded contraction, so the heat
is nonnegative. `wall_work_transfer` reports the last step and
`cumulative_wall_heat` sums accepted step transfers. The velocity-only wall event
leaves charge, cloud shape and fields unchanged. The momentum ledger covers
particle contact and excludes conductor and background stress. Snap, timing,
source-invariant and terminal state bounds describe the certificate.

All physical/clock/history work stages before publication. Ordinary writable
CPU strided storage and public identities are preserved; scratch can change on
error. Special-store ancestry and forbidden aliases reject. OS protection
changes, arbitrary custom setter failure and concurrent mutation/stepping remain
outside that ordinary-write guarantee.

Checkpoint tag `:yee_impact_longitudinal_pic` preserves the completed phase,
original configuration bits, verbatim fields, ordered particles and histories.
Elastic runs retain schema 1 and its original payload. When either wall is
nonelastic, schema 2 requires matching stored coefficients and policy tags and
includes the wall heat histories and total energy change. The root budget and
particle layout must also match. Restore detaches input, rebuilds the private
stages and reserves Vector capacity before publication. Matched strided
destinations retain their shape. Use `load_checkpoint!` for raw snapshots and
`load_archive!` for the existing checksummed run container.

The existing longitudinal manual suite includes compact independent physical-
volume/current/work, bounded travel-time refinement, mixed selected/nonselected
particles, carried remainder clearance, common-time rejection, branch,
late-failure/retry, view/empty/restart and concrete compiler controls. These now
pass in the earlier main run linked above. Restitution adds independent
two-wall ballistic and charged two-interval current/work controls, a late
unresolved departure with retry, and raw/archive continuation. Remote
acceptance for schema 2 and broader physical and resource qualification are
pending. Emission, circuits, multiple clusters, transverse walls, relativity and
GPU/MPI remain separate work.
