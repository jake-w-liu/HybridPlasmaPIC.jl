# Contributing to HybridPlasmaPIC.jl

## Verification

Use the hosted workflow for the package suite, formatting, Aqua, JET and
real MPI. Match evidence to the exact source revision. Begin with an existing
focused suite. Add a small regression or independent physical oracle when
current coverage cannot distinguish the behavior. State the expected value,
tolerance, and derivation or reference in that check. [CI guide](docs/CI.md)

The optional local entry point is `julia --project=. -e 'using Pkg; Pkg.test()'`.
`Pkg.test()` loads test-only dependencies. `HPIC_TEST_GROUP` selects a group
from [the test index](test/runtests.jl). For formatting, use the hosted
`format-candidate` suite or JuliaFormatter 1 with the repository configuration.
[Focused workflow](.github/workflows/implementation-essentials.yml)

## Source changes

- Reuse the physical owner for forces, change of phase, storage, diagnostics,
  and validation. Trace the complete public entry point and the failure path.
- Keep particle positions dimension-parametric and velocities three-component.
  Pass mutable state through the owning solver and workspace.
- For models with restart, verify the accepted clock, physical fields,
  particle state and applicable source or RNG phase after restore.
- State the geometry, precision and backend of each check. Device claims
  require actual hardware. Performance claims require matched workloads and
  recorded measurements.

## Publication

Review the candidate and its exact GitHub checks before integration. Record
failed evidence, keep existing gates intact, and verify the normal `main` run
on the published commit. Update the relevant model guide, the package tracker
and the changelog entry when public behavior changes. [Implementation workflow](docs/IMPLEMENTATION_WORKFLOW.md) · [Current handoff](docs/CLAUDE_HANDOFF.md)
