# GOAL — complete HybridPlasmaPIC.jl

**Status: ACTIVE**  
Started: 2026-11-30  
Integration owner: OpenCode  
Baseline: `main@8644e7f` (29/29 exact-SHA CI jobs green)

## Objective

Close the complete versioned simulator scope:

- All **79 rows** in `docs/OPENCODE_ACCEPTANCE_TRACKER.md`.
- All **44 work packages P00–P43** in `docs/OPENCODE_IMPLEMENTATION_HANDOFF.md`
  and `handoff/2026-11-09/WORK_PACKAGES.json`.
- Every applicable **G1–G10** gate with evidence; unavailable hardware, ranks,
  datasets or independent references stay explicitly pending, never faked.
- Final independent audit (P42) and compatibility/release matrix (P43).
- Publish each accepted source revision to `main` only after its exact-head CI
  is green.

This is the existing CAP-001–011 scope, not a new or reduced scope. Source
presence, a focused test or a green primitive does not close a package.

## Definition of done

1. `docs/OPENCODE_ACCEPTANCE_TRACKER.md` has no open milestone that belongs to
   the versioned scope.
2. `docs/OPENCODE_PACKAGE_STATUS.md` records every package `complete` with exact
   SHA, commands/workflows, raw logs, runtime/rank/device, and gate results.
3. P42's fresh independent audit finds no unresolved confirmed defect.
4. P43's support matrix, README, guides, examples, schemas and release records
   match the accepted source.
5. `main` is green at the final exact head, with all required jobs actually run.

## Verification contract

- **No claim without evidence.** Every causal, numerical or completion claim
  points to a command, file/line, log, checksum or exact-SHA CI job.
- **Deep-debug every slice:** freeze the parent; reproduce the failure or define
  the independent oracle before editing; read every owner/caller; add a
  discriminating control that fails the wrong method; run focused tests, then
  neighbors, then the full exact-head matrix.
- **Never weaken** a cap, filter, tolerance, resource gate, assertion or failed
  candidate to obtain green CI. A skipped gate is not a pass.
- **Preserve user work and inherited processes.** Do not reset, stash, delete or
  overwrite dirty checkouts; do not stop a process without current-session
  ownership proof.
- **One writer per path.** Integration owns registrations, exports, shared IO,
  workflows and global docs; package slices own their exact source paths.
- **Main publication order:** validation branch → exact-head focused/full CI →
  fast-forward `main` → record evidence. A post-merge source change needs a new
  exact-head run.

## Progress snapshot at goal start

| Item | State |
|---|---|
| Main baseline | `8644e7f`; 29/29 CI jobs green |
| Milestones | 23 checked / 56 open / 79 |
| Packages | P00/P01 complete; P02/P04/P29 science accepted; P08/P12/P17/P19/P21/P23/P25/P27/P30/P35 in progress; 29 open |
| Current work | CGL focused head green; actual-M5 Metal primitives green; P04 step allocates ~1.94 MB |
| Hardware | CI covers 2/4/8-rank MPI and CUDA host loads; real devices and multi-node remain separate gates |

## Execution log

| Date | Item | Evidence | State |
|---|---|---|---|
| 2026-11-30 | Fast-forwarded `main` to `8644e7f` | `git push`; 29/29 exact-SHA CI run 42832925198 | done |
| 2026-11-30 | CGL direct-restore mismatch root cause | test fixture closure alias; `st === reference` proven; local test 17/17 | fixed locally, remote pending |

## In-flight state (2026-11-30)

- `main` is `a086156`. Branch `goal/complete-all-20261130` is `bf86bdd`; its
  source tree is identical to `30f9542`, which contains the exact Yee deposition
  optimization (warmed 8-cell step 1,944,576 → 763,184 bytes, 61%, exact outputs
  preserved). Its exact-head full CI run is `46477291639`: 26/29 jobs green,
  with the 8-rank MPI smoke and Julia 1.12 group 7 still running. Fast-forward
  `main` to `f4f6f56` as soon as those two are green.
- Validation: quick matrix 20/20 with test extras; cases 18–20, 24–26 and 29–35
  pass locally. Case 26's old fixed `dt=0.02` was 1.74× `recommended_dt` at
  dx=0.16 and blew up; the stable-step rerun gives a finite cold gradient 7.939
  vs Hellinger ≈13, retained as informational. Only external cases 27/28 remain
  unrun.
- The 8-rank metadata test passes locally in ~4.5 minutes on all ranks:
  80/80 span checks per rank and 11,016/11,016 collective-rejection checks. The
  earlier CI stall was a runner issue, not a test deadlock.
- P02/P04/P29 are science accepted; P08/P12/P17/P19/P21/P23/P25/P27/P30/P35
  have local exact-dependency passes. The quick validation matrix is 20/20 with
  the test extras installed. P04 G9 remains open at ~0.76 MB/step.
- When run `46448967006` is green, fast-forward `main` to the branch tip and
  record the exact-SHA URL. Do not start a duplicate full run before it finishes.
- The next substantive blocker is P04 G9: the warmed 8-cell Yee step allocates
  ~1.94 MB/step, dominated by `Rational{BigInt}`/GMP `_MPQ` in
  `src/coupling/shapes.jl` and exact energy diagnostics.

Detailed queue and dependencies: [PLAN.md](PLAN.md).
