# Event-local longitudinal reflection

`YeeImpactLongitudinalPIC` is a distinct nonrelativistic CPU Float32/64 model.
The default policy admits one certified common contact cluster per external
step. Set `max_contact_clusters` to a larger integer to admit a sequence of
certified longitudinal reflections within one step. Each accepted cluster
ends a synchronized kick-drift-kick interval. The earlier one-cluster event,
rollback, restart and compiler controls passed on Julia 1.12.7 and 1.13.3.
Repeated-cluster runtime, convergence and cost verification remain pending.
[Earlier CI run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/41813949753)

```julia
state = YeeImpactLongitudinalPIC(grid;
    shape = YeeTriangularCloud(0.125),
    max_root_refinements = 128,
    max_contact_clusters = 3,
    normal_restitution = (0.5, 1.0))
init!(state, particles)
step!(state, particles, dt)
diagnostics = yee_impact_longitudinal_diagnostics(state, particles)
```

Use a closed 1D YeeGrid and explicitly select a fixed physical cloud half-width.
Particles may be one ParticleSet or an ordered one-based vector. The first
successful positive converted dt fixes the external step. The default root cap is
`precision(T)`. An override sets the finite bisection budget per cluster.
`max_contact_clusters` counts clusters, so simultaneous certified hits by
several particles occupy one slot. The default is one. The cap limits work and
a step still needs physical clearance through its entire duration. Nearest
hardware rounding, gradual underflow,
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
per-wall law `vplus = RN_T(-e*Q(vminus))` and continues on the exact
rational remaining time. A speed that rounds to zero cannot leave the wall and rejects.
The elastic coefficient retains the original native sign flip. Internal
durations/halves, gathers and q/m retain their original rational values through
canonical Boris. Actual constrained endpoints deposit the canonical current.
For `x_free=x+s*u`, the signed snap is `r_snap=wall-x_free`; the predictor residual
is separately `r_pred=r_snap+s*(u-u_star)`. Snap/history/source-sensitivity gates
use actual r_snap, while event-time conditioning uses r_pred. A four-ulp bound
on `|x|+|s*u|` is an explicit endpoint policy, not an unreported nudge.

The carried-error calculation retains physical hit-time intervals,
position/velocity/force uncertainty and the signed field-invariant defect
through each reflection. Only a just-certified selected center may start a
private interval on its own wall. Its speed must point strictly inward. The
physical departure bound certifies a positive prefix before the full wall
search resumes. Later same-wall returns and opposite-wall contacts are covered
when the numerical and physical certificates agree. Grazing, terminal/public
contact, unresolved ordering, exhausted event or refinement budgets and
inconclusive clearance reject the whole external candidate. The bounds apply
to one external step from its stored input. [Carried-error contract](BOUNDED_EVENT_COVERAGE_CONTRACT.md)

`last_work` rounds the total signed source work from the actual local fields and
currents. `last_impulse` rounds the sum of the represented currents from all
accepted intervals.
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
particle contact and excludes conductor and background stress. Over a cluster
sequence the snap distance and predictor timing histories report local maxima,
the snap energy bound adds all cluster estimates, and the physical time history
reports the maximum absolute hit-time enclosure about the numerical clock.
The terminal bounds include the final interval’s time misalignment.

All physical/clock/history work stages before publication. Ordinary writable
CPU strided storage and public identities are preserved; scratch can change on
error. Special-store ancestry and forbidden aliases reject. OS protection
changes, arbitrary custom setter failure and concurrent mutation/stepping remain
outside that ordinary-write guarantee.

Checkpoint tag `:yee_impact_longitudinal_pic` preserves the completed phase,
original configuration bits, verbatim fields, ordered particles and histories.
With the default one-cluster policy, elastic runs retain schema 1 and runs
with a nonelastic wall retain schema 2. Schema 3 records the larger cluster
budget, both restitution coefficients, and the same exact wall heat and total
energy histories as schema 2. Restore requires the same schema, root and cluster
budgets, restitution and particle layout. Completed checkpoints carry the
public physical state and receipts. All interval scratch is rebuilt during
restore. Restore detaches input and reserves Vector capacity before publication.
Matched strided destinations retain their shape. Use `load_checkpoint!` for raw snapshots and
`load_archive!` for the existing checksummed run container.

The longitudinal manual suite defines current/work, bounded travel-time
refinement, mixed selected particles, carried clearance, late failure/retry,
and raw/archive restart controls for the one-cluster path. Qualification of the
new policy still needs a charged three-or-more-interval source oracle, a
force-driven same-wall return, independent convergence and resource
measurement, and schema-3 failure/retry and raw/archive continuation. Capture,
emission, circuits, transverse material walls, relativity and GPU/MPI remain
separate work.
