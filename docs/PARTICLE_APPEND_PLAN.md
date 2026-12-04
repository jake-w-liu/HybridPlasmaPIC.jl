# Particle append and source growth

`append_particles!` checks the incoming species charge and mass and
validates any growth before appending. Destination arrays must support
resize, have coherent one-based axes and independent component backing,
and admit the requested length. Distinct source and destination
populations must not share backing storage. Self-append has its own
valid path. An empty source completes after the species-factor checks
without requiring destination growth. Ordinary resizable destination
arrays keep their identities.
[Append implementation](../src/particles/migration.jl).
[Growth preflight](../src/particles/particle_set.jl).

## Ionization birth admission

A selected birth batch validates growth for both destination populations
and rejects shared backing across species before reserving IDs, changing
primaries or appending either batch. The backing predicate follows known
parent/index relationships, including distinct wrappers that share a parent.
Calls with no births retain the existing no-growth behavior. Validation and
ordinary-store rollback do not cover fatal resource failure or hidden unsafe
pointer aliases.
[Ionization source owner](../src/particles/collisions.jl).

Migration uses complete prepared replacements and its own collective
publication boundary. [Migration contract](MIGRATION_STORAGE_PLAN.md).

## Evidence and qualification

The repair at `16c9776` passed revision-scoped CI and retained
complete-state append and ionization controls. The source-growth tests
exercise late invalid components, cross-population backing aliases,
independent wrappers and no-event cases.
[Particle growth tests](../test/test_particle_growth.jl).
[Ionization backing tests](../test/test_ionization_growth_alias.jl).

The pre-consolidation record in Git at `85fa93ec` retains rejected
candidates, measured ordinary and resource profiles, and their reference
revisions.
