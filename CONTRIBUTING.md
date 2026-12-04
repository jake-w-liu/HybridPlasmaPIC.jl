# Contributing to HybridPlasmaPIC.jl

## Verification

Run the package suite, formatting, Aqua, JET and real MPI checks on the hosted
workflows, and match the evidence to the exact source revision
([CI guide](docs/CI.md)). Start from an existing focused suite. When current
coverage cannot distinguish the behavior, add a small regression or an
independent physical oracle that states its expected value, tolerance, and
derivation or reference.

The optional local entry point is `julia --project=. -e 'using Pkg; Pkg.test()'`,
which loads the test-only dependencies. `HPIC_TEST_GROUP` selects one group
from [the test index](test/runtests.jl); unset or `all` runs every group. For
formatting, use the `format-candidate` suite of the
[focused workflow](.github/workflows/implementation-essentials.yml) or
JuliaFormatter 1 with the repository `.JuliaFormatter.toml`.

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

Review the candidate and its GitHub checks before integration, keep existing
gates intact, and confirm the normal `main` run on the published commit. When
public behavior changes, update the relevant model guide, the
[package status](docs/OPENCODE_PACKAGE_STATUS.md) and the
[changelog](CHANGELOG.md). The [continuation handoff](docs/CLAUDE_HANDOFF.md)
describes the full qualification and publication workflow.
