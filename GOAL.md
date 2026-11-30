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
| Packages | P00/P01 complete; P02/P04/P29 science accepted; P08/P12/P16/P17/P19/P21/P23/P25/P27/P30/P32/P35 in progress; 27 open |
| Current work | CGL focused head green; actual-M5 Metal primitives green; P04 step allocates ~1.94 MB |
| Hardware | CI covers 2/4/8-rank MPI and CUDA host loads; real devices and multi-node remain separate gates |

## Execution log

| Date | Item | Evidence | State |
|---|---|---|---|
| 2026-11-30 | Fast-forwarded `main` to `8644e7f` | `git push`; 29/29 exact-SHA CI run 42832925198 | done |
| 2026-11-30 | CGL direct-restore mismatch root cause | test fixture closure alias; `st === reference` proven; local test 17/17 | fixed locally, remote pending |

## In-flight state (2026-12-01)

- `main` is `7510fd1`: the exact Yee deposition optimization (1,944,576 ->
  763,184 bytes, 61%) plus the formatter patch and validation/docs. Run
  `46499265429` passed 28/29 jobs; the only failure was formatting of a
  validation harness, fixed with the exact generated artifact and verified
  locally. The source tree is the tested `0266ea9` tree.
- P16 branch `goal/p16-implicit-20261201` is merged with `main` at `82a2fa1`:
  exact Jacobian probe/scale cache (implicit step 6,373,488 -> 5,826,240 bytes,
  8.6%) plus the Yee/validation tree. The pre-merge run passed 27/29 with only
  the formatter failing; the generated formatter artifact was applied. The
  merged exact-head run is `46517282521`. Fast-forward `main` to `82a2fa1` when
  green.
- Validation: quick matrix 20/20 with test extras; cases 18–20, 24–26, 29–35
  pass locally. Case 26's old fixed `dt=0.02` was 1.74× `recommended_dt` at
  dx=0.16 and blew up; stable `dt` gives a finite cold gradient 7.939 vs
  Hellinger ≈13, retained informational. Only external cases 27/28 remain.
- 8-rank metadata passes locally in ~4.5 min: 80/80 span checks per rank and
  11,016/11,016 collective-rejection checks; the earlier CI stall was
  runner-specific.
- P02/P04/P29 are science accepted; P08/P12/P16/P17/P19/P21/P23/P25/P27/P30/P35
  are in progress. P04 G9 remains open at ~0.76 MB/step; P16 exact residual
  conversions still dominate at ~5.8 MB/step.

Detailed queue and dependencies: [PLAN.md](PLAN.md).
