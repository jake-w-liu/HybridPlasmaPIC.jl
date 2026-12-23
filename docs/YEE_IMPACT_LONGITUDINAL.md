# Event-local longitudinal reflection

`YeeImpactLongitudinalPIC` is a nonrelativistic, closed 1D, CPU Float32/64
cloud PIC model in which particle centers reflect off the two PEC plates inside
a step. Each accepted contact cluster ends a synchronized kick-drift-kick
interval, and the step continues for the remaining time.

The model certifies the order of all contacts with rigorous error bounds. It suits
few particles and few contacts. A step is refused when these bounds cannot separate
its contacts: a warm plasma of 1,024 markers, about one of which reached a plate in
each step, was [refused within four steps](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51267010214/job/158362460114).
For such a plasma use `YeeElectromagneticPIC` with
[reflecting plates](YEE_TERMINAL_CAPTURE.md#stationary-specular-particle-walls).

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

## Inputs and limits

- `grid` is a closed (non-periodic) 1D `YeeGrid`. `shape` sets a fixed cloud
  half-width. `background_charge` and `left_plate_charge` default to zero.
- `particles` is one `ParticleSet` or an ordered vector of them. Transverse
  velocities, transverse E and all of B must be zero.
- The first accepted positive `dt` fixes the step.
- `max_root_refinements` (default `2precision(T)`) is the bisection budget per
  cluster. It limits work; it is not a tolerance. A contact early in the step
  needs more than `precision(T)` bisections.
- `max_contact_clusters` (default 1) is the number of contact clusters allowed
  per step. Simultaneous hits by several particles share one cluster.
- `normal_restitution = (left, right)`, each in (0, 1], default `(1, 1)`
  (elastic). A non-elastic value that rounds to one at grid precision rejects.
- Nearest rounding and gradual underflow are required. Completed centers must
  be strictly interior. Call `init!` again after changing sources or
  configuration.

## Reflection law

Both walls and all quadratic trajectory branches are checked. At a contact the
model completes the final electric half-kick for the event duration, then sets

    v+ = RN_T(-e · Q(v-))

per wall and continues on the exact rational remaining time. An outgoing speed
that rounds to zero rejects. Internal durations, gathers and q/m stay rational
through the Boris map; only final velocities, positions, current and fields
round.

For a free drift `x_free = x + s·u`, the snap residual is `r_snap = wall - x_free`
and the predictor residual is `r_pred = r_snap + s·(u - u*)`. Snap and source
gates use `r_snap`; event-time conditioning uses `r_pred`. The snap must satisfy
`|r_snap| ≤ 4 ulp(|x| + s·(|v| + |u - v|))`. The start `v` and the kick `u - v`
count separately, because they cancel when a marker returns to the wall it left.
The bracket of each contact time must also be so
narrow that no particle moves more than 4 ulp of its reach within it.

The step carries physical bounds on hit time, position, velocity, force and the
field-invariant defect through each reflection
([carried-error contract](BOUNDED_EVENT_COVERAGE_CONTRACT.md)). The whole step
rejects on grazing or terminal contact, unresolved contact ordering, exhausted
cluster or refinement budgets, or inconclusive clearance. The bounds cover one
step from its stored input, not a whole run.

## Diagnostics

- `last_work`: total signed source work from the local fields and currents.
- `last_impulse`: summed represented current over all accepted intervals.
- `last_energy_defect`: particle energy change plus wall heat minus source work.
- `last_physical_energy_change`: change in particle plus field energy.
- `last_total_energy_defect`: the same including wall heat.
- Per wall: `last_wall_count`/`cumulative_wall_count` (zero-weight tracers
  included), `last_wall_impulse`/`cumulative_wall_impulse` with momentum
  `m·w·(Q(v-) - Q(v+))`, and `wall_work_transfer` (last step) /
  `cumulative_wall_heat` with heat `m·w·(Q(v-)² - Q(v+)²)/2 ≥ 0`.
- Error histories: `last_max_snap`, `last_snap_energy_bound`,
  `last_predictor_time_error`, `last_physical_time_error`,
  `last_position_error_bound`, `last_velocity_error_bound`. Over several
  clusters, snap and timing report maxima and the snap energy bound is summed.

Reflection changes only velocity; charge, cloud shape and fields are unchanged.
The momentum ledger excludes conductor and background stress.

## Checkpoint

Tag `:yee_impact_longitudinal_pic`. Use `save_checkpoint`/`load_checkpoint!` or
`archive_run`/`load_archive!`.

| Schema | Written when |
|---|---|
| 1 | `max_contact_clusters == 1`, both walls elastic |
| 2 | `max_contact_clusters == 1`, a non-elastic wall (adds wall heat histories) |
| 3 | `max_contact_clusters > 1` (adds the cluster budget and both coefficients) |

Restore requires the same schema, root and cluster budgets, restitution and
particle layout. Interval scratch is rebuilt on restore.

## Scope and tests

Not covered: capture (see [YeeAbsorbingLongitudinalPIC](YEE_ABSORBING_LONGITUDINAL.md)),
emission, circuits, transverse walls, relativity and GPU/MPI.

[`test/models/yee_impact_longitudinal_pic.jl`](../test/models/yee_impact_longitudinal_pic.jl)
compares free particles, and one in a constant field, with their exact paths
through up to three contacts in a step. It replays the bounce of a charged
particle in exact arithmetic with its current and wall ledgers. It also measures
the order in time and the error bounds, continues runs of all three schemas and
checks the refused contacts. The steps without a contact are tested in
[`test/models/yee_longitudinal_pic.jl`](../test/models/yee_longitudinal_pic.jl).
