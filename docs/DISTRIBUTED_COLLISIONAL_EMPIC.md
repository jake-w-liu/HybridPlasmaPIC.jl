# Actual-pencil electromagnetic PIC with local Coulomb collisions

`distributed_collisional_empic` adds cell-local nonrelativistic
[Coulomb scattering](LOCAL_COULOMB.md) to the rank-owned periodic
[distributed EMPIC](DISTRIBUTED_EMPIC_IMPLEMENTATION.md). It shares collision
cells, random streams, the publication transaction and the legacy checkpoint
schema numbering with the
[collisional ES wrapper](DISTRIBUTED_COLLISIONAL_ELECTROSTATIC.md); this
guide covers what differs.

## API

Load HybridPlasmaPIC, MPI and PencilFFTs. Every rank calls, collectively:

```julia
st = distributed_collisional_empic(inner, species;
    dt, rng = nothing, collision_seed = nothing,
    collision_stream = :sha256_cell_channel_counter_v1,
    coulomb_log, epsilon0, weight_to_number,
    u_floor = 1e-3, step_policy = :fixed,
    split_policy = :field_then_coulomb)
init!(st, species)
step!(st, species, h)
electromagnetic_diagnostics(st, species)
save_mpi_checkpoint(dir, st)
load_mpi_checkpoint!(st, dir; repartition = false, rng_redistribution = nothing)
```

`inner` is a `distributed_empic` that has not stepped yet, with `shape=CIC()`
(default), `shape=TSC()` or `shape=PCS()`. Pass exactly one of a stock `rng` per rank or a
shared [`collision_seed`](DISTRIBUTED_COLLISION_GLOBAL_STREAM.md). Seeded
runs can select `collision_stream=:philox4x32_10_cell_channel_counter_v1`.

## Requirements

The [collisional ES requirements](DISTRIBUTED_COLLISIONAL_ELECTROSTATIC.md#requirements)
apply, with these additions:

- The inner model must be nonrelativistic (`relativistic=false`).
  Fixed rows retain stored zero velocities and deposit charge. Use a
  symmetric logarithm matrix with zeros throughout each fixed row and
  column, including its diagonal. For example, with `mobile=[true,false]`,
  `coulomb_log=[10.0 0.0; 0.0 0.0]` enables only the first population's
  self collisions. A scalar zero disables all channels. Both splits retain
  the original species ordinals for the random streams.
- `dt` must be strictly below the inner spectral Maxwell CFL limit. Under
  `step_policy=:variable` it is the upper bound on each interval.
- `epsilon0 == weight_to_number` after conversion: Maxwell's source
  coefficient is `weight_to_number/epsilon0`, so equality keeps the inner
  unit coefficients.

## Step

`init!` takes full-time velocities and seeded E and B. It migrates particles,
forms charge, corrects the longitudinal E from Gauss's law, keeps the seeded
transverse E and B, and zeros J.

With the default `split_policy=:field_then_coulomb`, each positive step
runs the complete EM candidate first.

- The first step primes B and velocities from full time using `h`. Later
  steps center the magnetic gather with `h_prev/2`, and the kick and carried
  B update span `h_prev/2 + h/2`.
- Drift, midpoint current, continuity correction and the E update use `h`.
- E and positions reach the new integer time; B and velocities stay at the
  nominal offset `-h/2`.

Coulomb scattering then acts over `h` on the carried half-step velocities at
the new positions. It changes no position, charge, weight or field. J stays
the drift current that produced the step; the density endpoints, continuity
residual and fields are not recomputed, and no second Maxwell solve runs.
The next step uses the scattered velocities directly.

This is a first-order field-then-collision Lie split. Diagnostics report
post-collision kinetic energy and momentum with the carried E/B energy.

`electromagnetic_diagnostics` adds the same collision fields as the ES
wrapper: `split_policy`, `source_time`, `source_count`, `collision_stream`
when seeded, and `exact_source_time` and `collision_last_duration` under
variable stepping.

### Two-sided integer-time collisions

Pass `split_policy=:coulomb_field_coulomb` with a global `collision_seed`.
Both seeded stream policies, fixed and variable intervals, and CIC, TSC and
PCS are supported. Each interval must have a positive exact represented half.
The opening and closing halves use distinct random-stream keys at the same
source step and epoch.

The first opening half scatters the physical velocities from `init!`.
At later openings and at the closing endpoint, the source centers B using
the corresponding carried interval and gathers E and centered B at the
integer-time positions. A frozen Boris push maps the carried velocities
to the collision time. The source scatters for half the interval and maps
changed markers back with the opposite lag. Unchanged markers retain their
carried velocity bits.

The opening impulse enters the canonical Maxwell step and its deposited
drift current. The closing impulse changes only the migrated particle
velocities. It leaves the completed E/B/J and density endpoints in their
usual integer or carried phase. A zero interval leaves both source halves
and their clocks untouched.

`electromagnetic_diagnostics(...).collision_work` reports the opening,
closing and cumulative signed changes in kinetic energy and momentum.
Each receipt gives both the synchronized change and the change in stored
carried velocities. These are measured source transfers. The field
energy error and split convergence order require separate qualification.

## Checkpoint

The manifest is `pencil_collisional_empic_manifest.ser`. One checksummed
generation stores the complete nested EM state (the eleven E/B/J/rho_n/rho_np1
arrays, ordered particle leaves and phase), the fixed configuration, the
source ledger and either the full per-rank stock RNG or the seed and epoch.
Payload schemas 1–6 follow the
[collisional ES numbering](DISTRIBUTED_COLLISIONAL_ELECTROSTATIC.md#checkpoint).
The nested EM record uses schema 1 for CIC, 3 for TSC and 5 for PCS.
With fixed rows, the inner schema is 4 for CIC/TSC or 6 for PCS and
binds the mobility mask. Add 32 to the outer schema for either split.
The two-sided seeded split uses schemas 18, 20, 21 and 22 for SHA-256
fixed, SHA-256 variable, Philox fixed and Philox variable, respectively.
These bind the two stream domains and carry the exact source ledger.
Restore checks the closing carried work against the restored mechanical
budget and resumes at the saved source step and epoch. The record keeps the
receipts and the closing state for continuation.

Restore performs no current redeposit, field projection, B recentering,
priming, migration or Maxwell solve. The matching-layout and `repartition=true`
rules, including `rng_redistribution=:sha256_destination_rank_reseed_v1` for a
stock RNG, are the same as for the ES wrapper; see
[restore onto a different pencil layout](DISTRIBUTED_COLLISION_GLOBAL_STREAM.md#restore-onto-a-different-pencil-layout).
File-level behaviour follows the
[EMPIC checkpoint](DISTRIBUTED_EMPIC_IMPLEMENTATION.md).

## Tests

`test/test_distributed_empic_fixed_populations.jl` checks that the
constructor rejects fixed charge-only populations. No test yet steps the
collisional EMPIC or restores its checkpoint.
