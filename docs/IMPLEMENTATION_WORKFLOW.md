# Parallel implementation workflow

Updated 2026-12-03. Codex resumed after OpenCode contributed fixes, implementation and acceptance evidence. See the [current audit and implementation status](DEEP_DEBUG_TRACKER.md#current-progress). The full simulator goal remains incomplete.

The [OpenCode plan](OPENCODE_IMPLEMENTATION_HANDOFF.md) owns P00–P43, dependency ordering, parallel lanes and G1–G10 acceptance. The [79-row tracker](OPENCODE_ACCEPTANCE_TRACKER.md) maps every original requirement; the [original completeness plan](PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md) retains milestone history. The [audit tracker](DEEP_DEBUG_TRACKER.md#current-progress) retains checked revisions and historical failures. The [packet index](../handoff/2026-11-09/README.md) identifies all frozen work and hashes.

## Starting revision

The December audit starts from `main` at `f3fba9aecbeaae0009dd878feb4ff75157829d88`. The same commit passed [all 29 validation jobs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/46798933951). Keep the November handoff and its hashes as the historical record. Read the current tree and raw CI before accepting any implementation or measurement from either operator.

The December source work covers mixed-axis adaptive electrostatics, coupled
adaptive electromagnetic PIC, periodic and open electron transport, broader
gyrokinetic fields, stochastic sources, wall paths, radiation and antenna
forcing, mapped toroidal loading and magnetic seeding, and finite-mass
electron momentum and internal energy. The audit tracker records each integrated
change and its evidence. [Current audit](DEEP_DEBUG_TRACKER.md#current-progress).

## File ownership and parallel work

1. Assign one integration lead for module/exports, dependencies, workflows, shared IO codecs/unions, full-test registration and global docs. Each actual path has exactly one writer across all worktrees.
2. Assign independent sizeable slices under the plan's parallel-lane table. Freeze equations, interfaces, aliases, publication, phase and persistence first. Propose shared-owner hunks instead of editing another writer's file.
3. Collision/source and transport paths overlap; controller/calendar and parser/current owners overlap; implicit/explicit EM and boundary operators overlap. Serialize those owners or transfer a frozen complete result explicitly.
4. Require a full patch/file handoff with source base/hash, complete caller review, schema, source checks and explicit pending gates. The lead reads the complete final result, reconciles current source and preserves canonical physical policies.
5. During the implementation pass, review equations and each complete source
   path and commit the changes in the shared workspace. Design and execute
   verification after the implementation sweep. Keep executable, scientific
   and resource gates open until their evidence is available.

## Shared-machine and publication rules

No local Julia/parser/compiler/formatter/test/numerical-proxy/profiler/MPI/device workload. Preserve unrelated dirty work and inherited processes/CI. Stop only an exact active-task process proved launched in the current session. Do not reset, stash or delete the original primary.

Keep all numerical assertions, compiler caps/filters, the 34-entry compiler ledger and fixed resource limits unchanged. Download and inspect raw failures; do not suppress a gate or classify actual code failures as billing. Actual hardware is required for backend claims.

Use the existing remote `Implementation essentials` workflow for focused suites. `suite=format-candidate` prepares an exact formatter artifact for changed Julia files; review/apply its hunks only after the affected writer has handed off. Preparation success does not accept input formatting or physics. Re-run real full-CI formatting and complete exact-head checks afterward.

The current source-only pass defers new test dispatches. Keep new commits local
during this pass because every push starts the existing CI workflow. Earlier
jobs can finish. In the verification pass, publish the candidate and require
exact-revision CI before promotion to main. Record the checked SHA, runtime,
dependencies and applicable acceptance evidence. Read back main and its CI
after publication. Billing exceptions require direct evidence.

The release target is one canonical GitHub `main` branch containing the
accepted simulator and paper source. The [paper benchmark suite](../benchmark/tps_papers/README.md)
includes the initial published TPS commit and the extended studies through
`2cdc118` in local merge `6964091`. Each adaptive contour lane checks the
physical operator and publishes its completed plan receipt by rename. Adopt subsequent paper changes from an
identified committed revision and qualify the combined tree.
Consolidate auxiliary worktrees after recording the status of their changes.
For integrated idle checkouts, compare changes against the candidate and pin
original tips before removing the directories. Verify and archive any retained
manifest separately. Preserve dirty and active checkouts in place. An idle,
clean historical checkout with unreconciled commits can be moved into the
local worktree archive with a recovery record for its branch, commit and paths.
Retire remote branch refs after their
accepted source and required CI are on the canonical branch.

## Completion

The handoff plan covers 44 executable work packages and all 79 original milestones. The current milestone rows have 23 legacy checks, one complete milestone, and 55 open. Checked or complete rows account for 30.4% of the unweighted checklist. All eleven capability areas retain work. [Milestone tracker](OPENCODE_ACCEPTANCE_TRACKER.md).

Execute independent ready packages and their dependency joins. Full closure requires the complete model/support matrix, all applicable G1–G10 evidence, final whole-code audit and measured optimization, current docs, minimum/latest Julia compatibility, accepted main publication and its green CI.
