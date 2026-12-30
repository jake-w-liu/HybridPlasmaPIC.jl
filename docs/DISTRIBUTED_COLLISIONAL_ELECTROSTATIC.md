# Actual-pencil electrostatic PIC with local Coulomb collisions

`distributed_collisional_electrostatic_pic` adds cell-local nonrelativistic
[Coulomb scattering](LOCAL_COULOMB.md) to the rank-owned periodic
[distributed electrostatic PIC](DISTRIBUTED_ELECTROSTATIC_IMPLEMENTATION.md).
The [collisional EMPIC](DISTRIBUTED_COLLISIONAL_EMPIC.md) and
[collisional hybrid](DISTRIBUTED_COLLISIONAL_HYBRID.md) wrappers use the same
collision-cell ownership and stream rules. This guide owns those shared rules
and the ES/EM checkpoint schema numbering.

## API

Load HybridPlasmaPIC, MPI and PencilFFTs. Every rank calls, collectively:

```julia
st = distributed_collisional_electrostatic_pic(inner, species;
    dt, rng = nothing, collision_seed = nothing,
    collision_stream = nothing,
    coulomb_log, epsilon0, weight_to_number,
    u_floor = 1e-3, angle_law = :takizuka_abe,
    step_policy = :fixed, split_policy = :field_then_coulomb)
init!(st, species)
step!(st, species, h)
electrostatic_diagnostics(st, species)
save_mpi_checkpoint(dir, st)
load_mpi_checkpoint!(st, dir; repartition = false, rng_redistribution = nothing)
```

`inner` is a `distributed_electrostatic_pic` that has not stepped yet; build
it with `shape=CIC()` (default), `shape=TSC()` or `shape=PCS()`. Pass exactly one of `rng`
(a stock `Xoshiro` or `MersenneTwister` per rank) or `collision_seed` (one
shared integer in the UInt64 range, see the
[global-cell stream](DISTRIBUTED_COLLISION_GLOBAL_STREAM.md)). `coulomb_log`
is a scalar or a symmetric species-by-species matrix.

## Requirements

- 3D fully periodic CPU grid, Float32 or Float64, with nearest rounding and
  gradual underflow.
- All-mobile species in ordinary Vector particle sets; finite signed charge,
  positive mass, finite nonnegative weights. Empty local populations are valid.
- Zero background charge, `neutrality=:require` and `grid_dc=:project` on the
  inner model.
- `epsilon0` and `weight_to_number` positive and equal after conversion to
  grid precision. The Poisson coefficient is `weight_to_number/epsilon0`, so
  equality keeps the inner solver's unit coefficient; collision rates use the
  resolved values and the global cell widths.
- Ordered species owners, q/m, shape, grid, logs, `u_floor`, `dt` and the
  stream policy are fixed for the life of the wrapper. Particle counts may
  change through migration.

`step_policy=:fixed` requires every positive call to use exactly `dt`.
`step_policy=:variable` accepts any positive resolved interval `h <= dt`.
Both the cap and each positive interval must reach `2floatmin(T)`
before and after conversion to the grid type `T`. A zero interval
only validates ownership.

## Carried half-step velocities

1. The first step primes full-time velocities back by `h/2`. After that the
   force kick spans `h_prev/2 + h/2`, where `h_prev` is the last accepted
   interval.
2. The ES mover drifts, migrates particles and solves for charge and E once.
3. Coulomb scattering acts over `h` on the carried half-step velocities at the
   new integer-time positions. It changes no position, charge or weight, so
   no second Poisson solve runs. The next kick uses the scattered velocities.

The default `:field_then_coulomb` policy is a first-order Lie split.
Unequal weights conserve momentum and energy in expectation. Equal-weight
pairs conserve them to rounding.

With all Coulomb logarithms zero the step skips scattering and draws nothing,
and the field map equals the bare ES map.

## Synchronous Coulomb–Verlet–Coulomb

Set `split_policy=:coulomb_verlet_coulomb` with a shared `collision_seed`.
This split supports both fixed and variable intervals, with CIC, TSC or PCS
field shapes. Particles, velocities and fields publish at the full-time
boundary.

1. Scatter staged particles for `h/2` in their opening owner cells.
2. Gather the stored opening E and kick for `h/2`, then drift for `h`.
3. Route particles to their new owners and solve the closing charge and E.
4. Gather the closing E, kick for `h/2` and scatter again for `h/2`
   in the closing owner cells.

Each half has its own deterministic stream. Family 4 uses counter steps
`2*(step−1)` and `2*(step−1)+1` for opening and closing, respectively,
under the same accepted full-step count and initialization epoch.
Philox admits up to `2^31` full steps per epoch with this split.
Failed attempts leave both halves' keys available for retry.
Zero Coulomb logarithms leave the synchronous velocity-Verlet map.

## Collision cells

A particle collides in its canonical periodic floor cell, computed from the
global grid. CIC, TSC and PCS migrate particles by the same lower-cell anchor,
so every positive-weight particle must sit on the rank that owns its collision
cell. Each positive step checks this before the field step and again after
migration; a failure rejects the step on all ranks before scattering. Bins
cover only the rank's owned logical cells. No global particle or bin array is
allocated.

ES, EMPIC and hybrid check the fixed number of cell offsets and cursors before
binning. The particle buffers grow or shrink with the local population. A
particle array that shares storage with collision scratch, or a damaged stock
RNG cache, causes collective rejection before any rank scatters particles.

## Random streams

- **Stock RNG (`rng`).** Each rank owns a deep copy of the supplied stream and
  a candidate copy that active steps draw from. Ranks must use the same
  algorithm; the caller chooses the per-rank states. There is no automatic
  rank seeding or independence guarantee.
- **Global seed (`collision_seed`).** Draws are keyed by global cell, species
  channel, step and seed, independent of rank. Particle IDs must be distinct
  within each species and cell. `collision_stream` selects one of
  [two generators](DISTRIBUTED_COLLISION_GLOBAL_STREAM.md#choice-of-the-generator)
  and is refused without a seed.

## Clock, transaction and diagnostics

For carried half-step velocities the wrapper clock matches the inner
`time` and `step`. The synchronous split owns its clock and interval in
the wrapper. Its borrowed inner field holder remains initialized with
unprimed velocities and zero leapfrog clock. Read the physical clock
through the wrapper diagnostics and advance only through the wrapper.
For fixed steps the clock starts at zero and adds the represented `dt`
once per step. Diagnostics, steps, checkpoints and live transfers replay
those additions for both stock and seeded streams. A single multiplication
by the step count can round differently.
Variable stepping keeps the exact rational sum of accepted intervals and
rounds it once to grid precision for the public clock. `init!` resets the
clock and phase. It keeps the live stock RNG or advances the seeded epoch
on reinitialization.

Fields, particles, clock and RNG publish only after every rank finishes field,
collision and final preparation. A recoverable local error leaves the public
state and live RNG unchanged. MPI failure, resource exhaustion and concurrent
or rank-divergent calls are outside this guarantee.

`electrostatic_diagnostics` adds `split_policy`, `source_time` and
`source_count`, plus `collision_stream` (policy, seed, epoch) when seeded and
`exact_source_time` and `collision_last_duration` under variable stepping.
The synchronous split always exposes `velocity_phase=:synchronous_integer`,
the latest interval and `last_work`. The receipt gives the exact opening and
closing total energy and particle momentum, plus their signed changes
through the opening scatter, Verlet map and closing scatter. It measures
the represented update, including time-discretization and rounding errors.

## Checkpoint

`save_mpi_checkpoint` writes one checksummed generation under the manifest
`pencil_collisional_electrostatic_manifest.ser`: complete E/rho, ordered local
particles, phase, clock and either the full per-rank stock RNG or the seed and
epoch. It is not a plain ES checkpoint plus an RNG sidecar.

| Payload schema | Stream | Step policy |
| --- | --- | --- |
| 1 | stock RNG | fixed |
| 2 | SHA-256 global seed | fixed |
| 3 | stock RNG | variable (stores the exact elapsed sum) |
| 4 | SHA-256 global seed | variable (stores the exact elapsed sum) |
| 5 | Philox global seed | fixed |
| 6 | Philox global seed | variable (stores the exact elapsed sum) |

The symmetric ES split adds 16 to the seeded entries. It uses schemas
18 and 20 for SHA-256 fixed and variable intervals, and 21 and 22 for
Philox fixed and variable intervals. These bind the full-time wrapper
clock, latest interval, collision stage keys and accepted work. Restore
checks each signed work channel against the aggregate budget and verifies
the closing budget against the stored fields and particles. The prior
trajectory is outside this receipt check.

The nested ES record uses schema 1 for CIC, 2 for TSC and 3 for PCS. Collisional EMPIC
uses the carried policy's payload numbering.

A default restore needs the same rank count and ownership, precision, q/m,
fixed parameters, RNG algorithm and Julia runtime. Fields restore verbatim
with no migration or Poisson solve; particle counts may differ from the
destination's. A variable-step restore checks the exact sum against the
public clock, the last interval against `dt` and the count bounds.

`repartition=true` restores onto a different rank layout. A seeded wrapper
needs nothing more. A stock-RNG wrapper must also pass
`rng_redistribution=:sha256_destination_rank_reseed_v1`; see
[restore onto a different pencil layout](DISTRIBUTED_COLLISION_GLOBAL_STREAM.md#restore-onto-a-different-pencil-layout)
and [stock rank streams](DISTRIBUTED_COLLISION_GLOBAL_STREAM.md#stock-rank-streams-on-a-changed-layout).

Use a shared filesystem, trusted Serialization data and exclusive access to
the directory. Crash durability and cross-runtime stream continuation are not
provided.

## Tests

`test/mpi/pencil_collisional_electrostatic.jl` repeats complete runs of 4 ranks
with the serial models. The [stream tests](DISTRIBUTED_COLLISION_GLOBAL_STREAM.md)
cover each shape, both splits, both seeded streams, variable intervals and
restart with a different process grid or a different number of ranks.
They also compare the energy and momentum that each part of a symmetric step
reports. Further tests cover rank-local generators, their declared reseed and
rejected calls.
