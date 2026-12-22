# Contributing to HybridPlasmaPIC.jl

## Verification

Run the package suite, formatting, Aqua, JET and real MPI checks on the hosted
workflows, and match the evidence to the exact source revision
([CI guide](docs/CI.md)). A change comes with a test that fails without it.
The [test guide](test/README.md) says where the test belongs, how it finds an
independent expected value and how long it may take.

The optional local entry point is `julia --project=. -e 'using Pkg; Pkg.test()'`,
which loads the test-only dependencies. `test_args` selects files. For
formatting, use JuliaFormatter 1 with the repository `.JuliaFormatter.toml`, or
apply the `formatter.patch` that a failed formatting check in CI uploads.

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

Review each change before publication and keep existing gates intact.
Check the automatic GitHub run for the published commit on `main`. When
public behavior changes, update the relevant model guide, the
[package status](docs/OPENCODE_PACKAGE_STATUS.md) and the
[changelog](CHANGELOG.md). The [continuation handoff](docs/CLAUDE_HANDOFF.md)
describes the full qualification and publication workflow.
