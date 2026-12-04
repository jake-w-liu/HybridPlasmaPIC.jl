# Parallel implementation workflow

Updated 2026-12-04. See the [current audit and implementation status](DEEP_DEBUG_TRACKER.md#current-progress) and the [workspace cleanup record](DEEP_DEBUG_TRACKER.md#workspace-consolidation). The full simulator goal remains incomplete.

The [OpenCode plan](OPENCODE_IMPLEMENTATION_HANDOFF.md) owns P00–P43, dependency ordering, parallel lanes and G1–G10 acceptance. The [79-row tracker](OPENCODE_ACCEPTANCE_TRACKER.md) maps every original requirement; the [original completeness plan](PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md) retains milestone history. The [audit tracker](DEEP_DEBUG_TRACKER.md#current-progress) retains checked revisions and historical failures. The [packet index](../handoff/2026-11-09/README.md) identifies all frozen work and hashes.

## Starting revision

Start from the pinned revision in the [continuation handoff](CLAUDE_HANDOFF.md). The earlier December audit started from `main` at `f3fba9aecbeaae0009dd878feb4ff75157829d88`. The same commit passed [all 29 validation jobs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/46798933951). Keep the November handoff and its hashes as the historical record. Read the current tree and raw CI before accepting any implementation or measurement from either operator.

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
5. Review the equations and each complete source path before committing. Run the
   existing GitHub checks on the frozen candidate. Design additional scientific
   and resource checks as their models are completed, and record acceptance once
   the corresponding evidence is available.

## Shared-machine and publication rules

No local Julia/parser/compiler/formatter/test/numerical-proxy/profiler/MPI/device workload. Preserve unrelated dirty work and inherited processes/CI. Stop only an exact active-task process proved launched in the current session. Do not reset, stash or delete the original primary.

Keep all numerical assertions, compiler caps/filters, the 34-entry compiler ledger and fixed resource limits unchanged. Download and inspect raw failures; do not suppress a gate or classify actual code failures as billing. Actual hardware is required for backend claims.

Use the existing remote `Implementation essentials` workflow for focused suites. `suite=format-candidate` prepares an exact formatter artifact for changed Julia files; review/apply its hunks only after the affected writer has handed off. Preparation success does not accept input formatting or physics. Re-run real full-CI formatting and complete exact-head checks afterward.

Existing hosted runs retain their own revision scope. After the source pass,
prepare the formatter patch on the frozen candidate and read the existing
regressions before promoting the
combined source. Run the complete workflow against the exact proposed main
commit, and promote only after all jobs succeed. Record the checked SHA,
runtime, dependencies and applicable acceptance evidence. Read back main and
monitor the automatic push run at the exact published SHA. Wait for that
event to appear before starting another run at the same ref and SHA. The
workflow shares one concurrency group across those events. Billing
exceptions require direct evidence.

The historical group 2 recorded 2,815 and 2,848 seconds of file-level tests
on the minimum and latest Julia runtimes. The 38-job matrix split that
inventory through the oblique Hall history between groups 2 and 12.
The historical group 1 spent 2,134 seconds on the gathered storage pair on
minimum Julia and 1,709 seconds on latest. Its remaining files spent 1,101
and 1,128 seconds. Group 13 runs the pair together because the field suite
uses the midpoint fixture. These two splits preserve the complete unsharded
file order. In the qualification for `5d05412a`, group 13 took 29 minutes
23 seconds on the minimum Julia and 28 minutes 57 seconds on latest stable.
The 41-job matrix separates three
distributed FFT jobs from the real MPI smoke jobs and retains the six
physical-pencil model jobs at 2, 4 and 8 ranks on both Julia channels.
The staged 45-job matrix separates the existing restart checks across groups
7, 14 and 15 on both Julia versions. [Restart split and timings](../handoff/history/CI_RELIABILITY_PLAN.md#hosted-restart-suite-timing).
[Minimum Julia group 13](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47222855423/job/144669377828) · [Latest Julia group 13](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47222855423/job/144669377927).
[Minimum Julia timing](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47149683736/job/144407364538) · [Latest Julia timing](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47149683736/job/144407363880).
[Minimum Julia group 1](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47149683736/job/144407364491) · [Latest Julia group 1](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47149683736/job/144407363637).

The release target is one local branch and one GitHub branch, both named
`main`, containing the accepted simulator and
[TPS paper benchmark source](../benchmark/tps_papers/README.md).
Qualify the combined tree for every publication.

## Workspace consolidation

Inventory the full `PlasmaWorkspace` directory and its Git worktrees before
moving files. Compare eligible idle worktrees with a verified main revision or
the exact integrated source. Pin original tips before removing clean
worktrees. Use Git-aware relocation for idle historical checkouts that
contain source changes, notes or artifacts. Preserve each recovery path,
exact SHA, branch and local file inventory in the shared Git metadata.
Keep the primary checkout and active work in place during reconciliation.
Keep the separate repositories and research data under their existing
ownership.

Retire auxiliary branch refs after their accepted changes are on green
`main` and any remaining local or remote tips have recovery refs. Before
closing the cleanup, compare local `main` with GitHub `main`, check
`git status --porcelain`, `git worktree list`, `git for-each-ref refs/heads`
and `git ls-remote --heads origin`. Record the resulting workspace layout
and remaining recovery location in the tracker.

## Completion

The handoff plan covers 44 executable work packages and all 79 original milestones. The current milestone rows have 23 legacy checks, one complete milestone, and 55 open. Checked or complete rows account for 30.4% of the unweighted checklist. All eleven capability areas retain work. [Milestone tracker](OPENCODE_ACCEPTANCE_TRACKER.md).

Execute independent ready packages and their dependency joins. Full closure requires the complete model/support matrix, all applicable G1–G10 evidence, final whole-code audit and measured optimization, current docs, minimum/latest Julia compatibility, accepted main publication and its green CI.
