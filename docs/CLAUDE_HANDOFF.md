# HybridPlasmaPIC continuation handoff

This page is the starting point for the next engineer or AI agent. The full
simulator scope is the 44 work packages P00–P43. The handoff does not track
status itself. These documents do:

- [Package status](OPENCODE_PACKAGE_STATUS.md): the 44-package chart.
- [Milestone tracker](OPENCODE_ACCEPTANCE_TRACKER.md): the 79 original requirements.
- [Package plan](OPENCODE_IMPLEMENTATION_HANDOFF.md): per-package scope, dependencies, parallel lanes and the G1–G10 acceptance gates.
- [Support matrix](OPENCODE_SUPPORT_MATRIX.md): which model families exist and in what scope.
- [CI guide](CI.md): hosted workflows, Julia versions and gates.

## Where things are

- `main` on GitHub carries the implementation work. The last fully qualified
  revision and the latest GitHub checks are in the [package status](OPENCODE_PACKAGE_STATUS.md).
- Resume from GitHub `main`. Use “Further implementation needed” in the
  package tracker to choose the remaining source work. Assign disjoint paths and
  integrate each completed implementation by source review.
- GitHub has one working branch, `main`. The retired December 4 staging
  history remains in the [archive tag](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/tree/archive/staged-limited-heat-and-em-pairs-20261204).
  Local retired worktree recovery points remain under `refs/archive/`.
- The November packet in [handoff/2026-11-09](../handoff/2026-11-09/README.md)
  is frozen history. Do not edit it.

Start new work in a fresh worktree from the branch you are continuing. Never
reset, stash or remove a checkout that holds unique changes.

## Working rules

1. **No local Julia.** Do not run Julia, tests, the parser, compilers,
   formatters, profilers, MPI or device jobs on the shared development
   machine. Implement by source review; qualify on GitHub.
2. **Never weaken tests.** Keep every numerical assertion, tolerance, resource
   limit, Aqua check and the JET report cap (`JET_TOTAL_BASELINE` in
   `test/test_jet.jl`) as they are. If the suite cannot detect the behaviour
   you changed, add a regression or an independent oracle.
3. **Read raw evidence.** Download and read full job logs for failures. Do not
   call a code failure a billing or runner problem without direct GitHub
   evidence. Claim GPU or multi-node support only from runs on that hardware.
4. **Leave other work alone.** Preserve unrelated uncommitted changes. Stop a
   process only if you launched it in the current session.
5. **One writer per path.** For parallel work, one integration lead owns
   module exports, dependencies, workflows, shared IO codecs, test
   registration and global docs. Each slice agent gets an explicit path list
   and proposes hunks for shared files. The lane table and handoff contents
   are in the [package plan](OPENCODE_IMPLEMENTATION_HANDOFF.md#working-order-and-parallel-lanes).

## Qualification and publication

1. Review the equations, production entry points and restart phase of each
   implementation. Commit the changes, update the tracker and push to `main`.
2. Continue the remaining implementations. During this phase, use source
   review and let the automatic GitHub push workflow run.
3. Once the source work is in place, use focused hosted suites from
   `Implementation essentials`. Use the hosted formatter patch if needed.
4. Verify the full `HybridPlasmaPIC CI` run on the final published revision
   with Julia 1.12 and latest stable. Let the automatic run register before
   dispatching the same workflow for the same ref and SHA.
5. Record the result in the [package status](OPENCODE_PACKAGE_STATUS.md). A
   package reaches `complete` when every applicable G1–G10 gate passes.

## Picking up remaining packages

Pick a package that is ready in the [package status](OPENCODE_PACKAGE_STATUS.md)
chart, read its section in the [package plan](OPENCODE_IMPLEMENTATION_HANDOFF.md#detailed-work-packages),
and check its model doc and the support matrix for what already exists.

| Packages | Remaining source work | Evidence needed |
|---|---|---|
| P03, P08, P10–P11, P39 | Native decomposition, collision schedules and source growth across layouts and devices | Canonical global IDs and cells, no RNG drift when rank count changes, rollback, measured multi-node scaling |
| P05–P07 | Moving and wider material boundaries, absorber spectra, grouped contacts, scheduled species, boundary/backend composition | Charge and work at contact, reflection and transmission, late rollback, restart |
| P13–P15 | More resident CUDA and Metal families and geometries; multi-GPU phase and source transfer | Current, Gauss law, restart, rollback and scaling on target hardware |
| P16–P18, P30–P31 | Implicit orbit and geometry intersections, true-error control, source scheduling, boundaries and backends | Nonlinear and assembled residuals, amplification and error, failure reuse, restart, cost at matched error |
| P20, P22–P24 | Annular axis and imported geometry, kinetic EM gyrokinetics, adaptive material and operator integration, thermal feedback, local subcycling | Geometry and adjoints, field and particle constraints, remesh work, boundaries, restart |
| P25 | Pinned kinetic wave matrix and independent reference inputs | Frozen parameters, fit windows, uncertainty and refinement before trends or tolerances are accepted |
| P33–P34 | Open cold-front, inertia and material transport; native and device composition | Pressure and thermal work, boundary response, source phase, restart, scale |
| P36–P38, P40–P41 | Stateful reaction and RF feedback, moving charged trajectories, neutral coupling, higher-order source laws, nonperiodic tensor heat, finite electron dynamics | Independently derived rates; momentum, energy and charge balance; RNG or source replay; timestep refinement |

Packages at their qualification gate need hosted runs, not new source. P42
closes with an independent whole-code audit and measured optimization; P43
with the final compatibility matrix, release and docs.

## Workspace consolidation

Before moving or deleting anything, inventory the `PlasmaWorkspace` directory
and every Git worktree. Pin each tip under `refs/archive/` before removing a
clean worktree, and use Git-aware moves for idle checkouts that hold source,
notes or artifacts. Keep separate repositories and research data where they
are. Retire a branch or a temporary qualification ref (for example the
`origin/codex/*` refs) only after its accepted content is on green `main` and
any remaining tip has a recovery ref.

To close a cleanup, compare local and GitHub `main` and check
`git status --porcelain`, `git worktree list`, `git for-each-ref refs/heads`
and `git ls-remote --heads origin`.

The release target is one local and one GitHub branch, both `main`, holding
the qualified simulator and the [TPS paper benchmarks](../benchmark/tps_papers/README.md).
