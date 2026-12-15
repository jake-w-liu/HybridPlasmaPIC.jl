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

- GitHub `main` carries the implementation. Compare the last qualified
  [revision](OPENCODE_PACKAGE_STATUS.md) with the [latest checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/workflows/HybridPlasmaPIC-CI.yml?query=branch%3Amain).
  [Open defects](DEEP_DEBUG_TRACKER.md#open-defects) records repairs awaiting hosted results.
- Resume from GitHub `main`. The nine remaining source packages have moved to
  qualification for the combinations in the support matrix. Check the latest
  run and [defect tracker](DEEP_DEBUG_TRACKER.md#open-defects) first. Compare
  failures with the source at the failing commit before changing current code.
- GitHub has one working branch, `main`. The retired December 4 staging
  history remains in the [archive tag](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/tree/archive/staged-limited-heat-and-em-pairs-20261204).
  Local retired worktree recovery points remain under `refs/archive/`.
- The November packet in [handoff/2026-11-09](../handoff/2026-11-09/README.md)
  is frozen history. Do not edit it.

Use detached worktrees from the current `main` for parallel tasks. Never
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

1. Review the equations, production entry points and restart phase. Commit
   each implementation with its guide and tracker changes and push to `main`.
   For work co-authored by Codex, include the Git trailer
   `Co-authored-by: Codex <267193182+codex@users.noreply.github.com>`.
   Preserve original authorship when integrating other contributions.
2. Check hosted formatting, JET, fixed-source EMPIC and two-rank MPI results.
   Apply the hosted format patch to matching source and inspect every change.
3. Use focused GitHub suites from `Implementation essentials` and the model
   guides for scientific and restart checks. Record device, allocation and
   scaling results separately. Reopen a package if a required path is missing.
4. Verify the full `HybridPlasmaPIC CI` run on the final published revision
   with the latest stable Julia 1.x release. Let the automatic run register before
   dispatching the same workflow for the same ref and SHA.
5. Record the result in the [package status](OPENCODE_PACKAGE_STATUS.md). A
   package reaches `complete` when every applicable G1–G10 gate passes.

## Picking up remaining packages

Use the [summary](OPENCODE_PACKAGE_STATUS.md#summary) to choose a package.
The package row names its remaining work and model guide. Follow the
corresponding [deliverables and acceptance criteria](OPENCODE_IMPLEMENTATION_HANDOFF.md#packages).
Keep scientific qualification, hardware measurements and source work
separate. P42 covers the independent audit and measured optimization.
P43 covers compatibility, release and final documentation.

## Workspace consolidation

On December 15, 79 clean detached worktrees were retired after matching
their commits, patches or file contents to the history of the green
`1dc9babc` revision. Their local recovery refs are under
`refs/archive/hpic-cleanup/20261215/`. The remaining 238 archived worktrees
included 213 with changes, 10 with ignored files and 15 clean copies with
integration differences. Recovery refs pin commits only. Preserve the
working files in those copies during reconciliation.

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
