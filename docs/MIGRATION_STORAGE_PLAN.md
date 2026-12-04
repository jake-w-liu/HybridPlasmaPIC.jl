# Particle migration ownership and storage

`migrate_particles!` and `mpi_migrate_particles!` move complete particle
records. Population identity, q/m, and non-position fields are preserved.
Migration validates finite coordinates, population storage and species
factors. It prepares compatible kept/outbound subsets and incoming
replacements in private storage. Particle components are published only
after the complete prepared replacement is admitted. Periodic wrapping
changes the candidate position and does not write through a shared input
array.
[Local migration](../src/particles/migration.jl).
[MPI migration](../src/parallel/mpi.jl).

## Periodic ownership

On a periodic axis, the wrapped position is in the half-open interval
`[lo, hi)`. If remainder evaluation rounds to the upper endpoint, the
shared coordinate helper folds it to `lo` before classification or
publication. `apply_periodic!`, `rank_of_position` and migration
preparation therefore agree at seams, including negative half-ulp
and subnormal inputs. Nonperiodic loss uses its existing boundary policy.
[Canonical coordinate](../src/boundaries/periodic.jl).
[Rank classification](../src/parallel/domain_decomposition.jl).

## Collective admission and publication

Before transport, all ranks participate in preflight, including checks
for position reads, compatible replacement types and valid MPI byte counts
and displacements. After transport, all ranks admit their incoming
assemblies before any rank publishes. Predictable local input failures can
therefore reject collectively, leaving the last public population usable
for a later valid call. MPI loss and fatal resource failure are outside
this publication contract.

Append-only growth has a separate preflight. Transport prepares complete
replacements instead of appending piecemeal into live populations.
[Particle append and source growth](PARTICLE_APPEND_PLAN.md).

## Evidence and qualification

The migration storage repair at `7c6e1e4` passed the recorded exact-revision
CI, focused truncation/alias/recovery cases and real 2/4/8-rank checks.
The half-open seam repair at `e8925e8` passed its separate exact-revision
CI and retained ordinary output/allocation comparisons. Coverage includes
mixed periodic layouts, empty ranks, incompatible destination storage,
whole-population rollback and valid reuse after collective rejection.
[Storage controls](../test/test_migration_storage.jl).
[Collective storage controls](../test/test_migration_storage_mpi.jl).
[Seam controls](../test/test_periodic_migration.jl).
[Collective seam controls](../test/test_periodic_migration_mpi.jl).

Prior single-node timings are not cluster scaling evidence. The
pre-consolidation data, rejected probes and named resource baselines are
retained in Git at `85fa93ec`.
