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
    collision_stream = :sha256_cell_channel_counter_v1,
    coulomb_log, epsilon0, weight_to_number,
    u_floor = 1e-3, step_policy = :fixed)
init!(st, species)
step!(st, species, h)
electrostatic_diagnostics(st, species)
save_mpi_checkpoint(dir, st)
load_mpi_checkpoint!(st, dir; repartition = false, rng_redistribution = nothing)
```

`inner` is a `distributed_electrostatic_pic` that has not stepped yet; build
it with `shape=CIC()` (default) or `shape=TSC()`. Pass exactly one of `rng`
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
A zero interval only validates ownership; a nonzero interval that rounds to
zero is rejected.

## Step

1. The first step primes full-time velocities back by `h/2`. After that the
   force kick spans `h_prev/2 + h/2`, where `h_prev` is the last accepted
   interval.
2. The ES mover drifts, migrates particles and solves for charge and E once.
3. Coulomb scattering acts over `h` on the carried half-step velocities at the
   new integer-time positions. It changes no position, charge or weight, so
   no second Poisson solve runs. The next kick uses the scattered velocities.

This is a first-order field-then-collision Lie split. It makes no symmetric
split or exact discrete energy claim. Unequal weights conserve momentum and
energy in expectation; equal-weight pairs conserve them to rounding.

With all Coulomb logarithms zero the step skips scattering and draws nothing,
and the field map equals the bare ES map.

## Collision cells

A particle collides in its canonical periodic floor cell, computed from the
global grid. Both CIC and TSC migrate particles by the same lower-cell anchor,
so every positive-weight particle must sit on the rank that owns its collision
cell. Each positive step checks this before the field step and again after
migration; a failure rejects the step on all ranks before scattering. Bins
cover only the rank's owned logical cells. No global particle or bin array is
allocated.

## Random streams

- **Stock RNG (`rng`).** Each rank owns a deep copy of the supplied stream and
  a candidate copy that active steps draw from. Ranks must use the same
  algorithm; the caller chooses the per-rank states. There is no automatic
  rank seeding or independence guarantee.
- **Global seed (`collision_seed`).** Draws are keyed by global cell, species
  channel, step and seed, independent of rank. Particle IDs must be distinct
  within each species and cell. Seeded runs can select
  `collision_stream=:philox4x32_10_cell_channel_counter_v1`. See the
  [global-cell stream](DISTRIBUTED_COLLISION_GLOBAL_STREAM.md).

## Clock, transaction and diagnostics

The inner `time` and `step` are the physical clock; the wrapper's
`source_time` and `source_count` must match them. Variable stepping keeps the
exact rational sum of accepted intervals and rounds it once to grid precision
for the public clock; each accepted step must advance it. `init!` resets the
clock and phase but keeps the live stock RNG (a seeded wrapper advances its
epoch instead). Advance only through the wrapper: stepping the bare inner
model is detected as a ledger mismatch and rejected.

Fields, particles, clock and RNG publish only after every rank finishes field,
collision and final preparation. A recoverable local error leaves the public
state and live RNG unchanged. MPI failure, resource exhaustion and concurrent
or rank-divergent calls are outside this guarantee.

`electrostatic_diagnostics` adds `split_policy`, `source_time` and
`source_count`, plus `collision_stream` (policy, seed, epoch) when seeded and
`exact_source_time` and `collision_last_duration` under variable stepping.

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

The nested ES record uses schema 1 for CIC and 2 for TSC. Collisional EMPIC
uses the same payload numbering.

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

`test/test_distributed_collisional_rank_streams.jl` (run by
`test/test_distributed_models_extended.jl` at 2 MPI ranks) saves a
stock-RNG collisional ES run on half the ranks and restores it on all of them.
It checks the redistribution admission rules, the derived per-rank seeds
against an independent oracle, exact field and particle records, and bitwise
continuation on an identical layout. No test yet exercises seeded ES streams
or variable intervals.
