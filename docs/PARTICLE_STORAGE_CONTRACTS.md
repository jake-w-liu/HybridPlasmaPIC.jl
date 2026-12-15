# Particle storage contracts

Particle operations that write arrays check storage before they change
anything. A rejected call raises `ArgumentError` or `DimensionMismatch` (on
MPI, collectively on every rank) and leaves the public particles and outputs unchanged. The alias checks
cover admitted public storage and known wrappers; independently wrapped unsafe
pointers, arbitrary custom storage and fatal resource failure are outside
these contracts. The shared alias and growth predicates live in
`src/particles/particle_set.jl`.

## Gathered push storage

`push_gathered!(ps, E, B, dt; xmid = nothing)` (`src/particles/boris.jl`)
reads per-particle fields and writes positions and velocities.

- `E` and `B` are tuples of one-based, particle-length vectors. Read-only
  field components may share storage with each other or with unchanged
  particle weights or metadata.
- A field that overlaps a written position or velocity is rejected. For
  example, passing `reverse(v[1])` as an electric field would let one particle's
  velocity write change a later particle's field read.

### Midpoint output storage

When `xmid` is supplied it receives `x^n + (dt/2) v^{n+1/2}` and must hold one
writable, one-based vector per spatial dimension. Each vector must be
independent of the particle arrays (including positions), the gathered fields
and the other midpoint vectors. Ranges and other read-only or special-store
wrappers are rejected. `xmid = nothing` writes no midpoint.

CPU and Metal share the `_check_gathered_field_storage` preflight, which
revalidates particle storage in case a component was resized. Rejection comes
before CPU mutation or Metal launch, including zero-step calls.

Tests: `test/test_gathered_field_storage.jl`,
`test/test_gathered_midpoint_storage.jl`; on Metal,
`test/test_gathered_field_metal.jl` and `test/test_gathered_midpoint_metal.jl`
(run from `test/test_gpu_backend.jl`).

## Moment storage

Moment deposition (`_validate_moment_storage` in `src/coupling/moments.jl`)
checks every buffer before it clears or accumulates anything:

- grid outputs and scratch have the expected dimensions and independent
  writable storage;
- particle scratch has the expected element type, axes and length, and shares
  no storage with grid arrays or any population's inputs (an overlap with a
  weight array would corrupt both the weight and the moment);
- every population and destination is admitted before the first write.

Independent writable views and documented sequential scratch reuse remain
valid. The serial and MPI paths share these checks; the MPI path tells all
ranks about a predictable rejection before deposition and reduction.

Tests: `test/test_moment_storage.jl`, `test/test_moment_storage_mpi.jl`.

## Shape stencils: NGP nearest node

NGP picks the nearest node with ties going to the larger index, deposits and
gathers with unit weight, then wraps the periodic index. The shared helper is
`_ngp_node(s) = round(s, RoundNearestTiesUp)` in `src/coupling/shapes.jl`. It
rounds directly rather than computing `floor(s + 0.5)`, whose extra rounding can
push a coordinate just below a tie onto the next node. CPU scalar and vector
gather, deposition and moments share this stencil, and the Metal extension
uses the same conversion. CIC and TSC keep their own weights and tie rules.

Tests: `test/test_ngp_boundaries.jl`, `test/test_ngp_metal_boundaries.jl`.

## Collision storage

BGK, Coulomb, elastic neutral and ionization calls check particle axes before
reading velocities or positions. Active velocity updates require independent
writable components. Scratch views can use disjoint slices of one array.
Repeated destinations and views that can overwrite their own indices are
invalid. Ionization checks both species before drawing and validates their
growth separately once it knows the birth count. See `test/test_collisions.jl`.

## Append and source growth

`append_particles!(dest, src)` in `src/particles/migration.jl` requires
matching charge and mass and consistent source axes. A valid empty
source returns after these checks. For a nonempty source the destination
needs independent, resizable, one-based components and enough capacity.
Distinct populations cannot share backing storage. Self-append is allowed.
The operation preserves the identities of ordinary destination vectors.

Ionization births (`ionize_mcc!` in `src/particles/collisions.jl`) validate
growth for both the electron and ion destinations and reject shared backing
between them before reserving IDs, changing primaries or appending. Calls with
no births keep the no-growth path.

Tests: `test/test_particle_growth.jl`, `test/test_ionization_growth_alias.jl`.

## Migration

`migrate_particles!` (`src/particles/migration.jl`) and `mpi_migrate_particles!`
(`src/parallel/mpi.jl`) move whole particle records and keep population
identity, q/m and all non-position fields. Migration checks finite coordinates,
storage and species factors, builds the kept, outbound and incoming
replacements in private storage, and publishes only after the full replacement
is accepted. Periodic wrapping never writes through a shared input array.
An outbound dense vector is gathered once. A custom indexed result is
copied before wrapping, since the result may share the input's storage.

**Periodic seams.** A periodic axis owns the half-open interval `[lo, hi)`. A
wrapped remainder that rounds up to `hi` folds to `lo`
(`_periodic_coordinate` in `src/boundaries/periodic.jl`). `apply_periodic!`,
`rank_of_position` and migration therefore agree at seams, including negative
half-ulp and subnormal inputs. Nonperiodic loss follows each boundary's own
policy.

**Rank boundaries.** Each rank owns its stored lower face and excludes its
upper face. Migration uses the same cuts as `rank_bounds`. At a coordinate
where several cuts coincide, the last such lower face owns the coordinate.
The end of the last rank is the supplied box length, even at `floatmax`.

**MPI.** Every rank runs the preflight (position reads, replacement types,
MPI byte counts and displacements) before transport. All ranks accept their
incoming data before any rank publishes, so a predictable local failure is
rejected on every rank and the previous population stays usable. MPI
communication loss is out of scope.
Each source message is decoded from its own slice of the receive buffer.
The [migration comparison](../benchmark/migration_allocations.jl) sends
one eighth or all of 32,768 markers per rank in both precisions. It requires
identical marker records and counts with lower bytes and allocations on
both ranks.

[The two-rank run on Julia 1.13.5](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49454978235/job/152237600391)
passed every comparison with `89657ff2`. Rank zero reported the following
warmed complete-call costs at `65c604df`. Both ranks checked record equality,
the global move count and reductions in both costs.

| Precision | Moved per rank | Bytes before | Bytes after | Allocations before | Allocations after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Float32 | 4,096 | 5,834,136 | 5,374,344 | 4,479 | 376 |
| Float32 | 32,768 | 14,948,976 | 11,274,160 | 33,123 | 348 |
| Float64 | 4,096 | 9,119,208 | 8,429,976 | 4,479 | 376 |
| Float64 | 32,768 | 24,910,528 | 19,400,704 | 33,123 | 348 |

Tests: `test/test_migration_storage.jl`, `test/test_migration_storage_mpi.jl`,
`test/test_periodic_migration.jl`, `test/test_periodic_migration_mpi.jl`.
