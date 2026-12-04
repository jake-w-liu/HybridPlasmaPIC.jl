# GOAL — complete HybridPlasmaPIC.jl

**Active.** OpenCode started this goal on November 30, 2026. Codex owns the
current integration. The original `main@8644e7f` baseline passed 29/29 CI jobs.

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
6. Local and GitHub development branches are consolidated into `main`.
   Preserve archived source, evidence and original worktree changes.

## Verification contract

- **No claim without evidence.** Every causal, numerical or completion claim
  points to a command, file/line, log, checksum or exact-SHA CI job.
- Freeze each source parent and read its owners, callers, equations and phase
  before integration. Run the existing focused and full checks on GitHub.
  Independent scientific and resource controls belong to each completed model's
  acceptance record.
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

## Current progress

The [audit and implementation tracker](docs/DEEP_DEBUG_TRACKER.md) records the
workspace cleanup and exact-revision CI. Published `5d05412a` passed all 41
qualification jobs on Julia 1.12.7 and 1.13.4. It carries the simulator's
TPS studies, collision and clock changes, adaptive materials, wall and
inflow policies, and heat checkpoints. The GitHub push run tracks the
published revision. Newer implementations remain under qualification.
[Published revision qualification](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47222855423) · [Main push](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47239579891) · [Implementation workflow](docs/IMPLEMENTATION_WORKFLOW.md).

## Progress snapshot at goal start

| Item | State |
|---|---|
| Main baseline | `8644e7f`; 29/29 CI jobs green |
| Milestones | 23 checked / 56 open / 79 |
| Packages | P00/P01 complete; P02/P04/P29 science accepted; P08/P12/P16/P17/P19/P21/P23/P25/P27/P30/P32/P35 in progress; 27 open |
| Hardware | CI covers 2/4/8-rank MPI and CUDA host loads; real devices and multi-node remain separate gates |

## Execution log

| Date | Item | Evidence | State |
|---|---|---|---|
| 2026-11-30 | Fast-forwarded `main` to `8644e7f` | `git push`; 29/29 exact-SHA CI run 42832925198 | done |
| 2026-11-30 | CGL direct-restore mismatch root cause | test fixture closure alias; `st === reference` proven; local test 17/17 | fixed locally, remote pending |

## Historical snapshot from December 1, 2026

- The December 1 main revision was `c1a700c`. The merged P16+Yee tree passed exact-head run
  `46517282521` **29/29** at `82a2fa1`. The P16 residual-hoist run
  `46537275588` passed 28/29 with only the formatter failing; the exact
  generated patch was applied and `main` fast-forwarded. It includes the Yee
  deposition optimization (61%), the P16 Jacobian cache and residual hoist
  (6,373,488 -> 5,510,496 bytes, 13.5% total), validation fixes and formatter
  patches.
- P16 remains `in progress`: exact residual conversions still dominate the
  5.51 MB/step cost; true residual/scaling/Jv/GMRES budgets, the timestep
  advisory and further FFT/Krylov work remain open.
- P32 is `in progress`: commits `e3c1008`/`7e26725` on `main` add independent
  D2/3 Float32/64 SBP-adjoint, div-curl, curl-grad and exact
  power/current/Poynting face-work checks (22/22). The first slice passed 29/29;
  the face-work run `46569194078` passed 28/29 with only the formatter failing,
  fixed with the exact artifact. The uniform upstream equilibrium control
  (J=0, rate=0, zero ledger residual) passes 16/16; exact-head run
  `46583509742` passed 29/29 at `c1a700c`. Existing open-Hall
  essentials passed 34/34. A nonzero-SAT perturbation run returned the
  strict density/moment admission error. The original run is documented in
  the [execution log](docs/OPENCODE_EXECUTION_LOG.md#p32-nonzero-sat-perturbation-rejected-2026-12-01). The physical
  SAT/reflection regime, pressure/free-energy ledgers, reservoir/birth phase,
  bounded time control and full RNG/controller restart remain open.
- Validation: quick matrix 20/20 with test extras; cases 18–20, 24–26, 29–35
  pass locally. Case 26's stable-dt cold gradient is 7.939 vs Hellinger ≈13 and
  remains informational; only external cases 27/28 are unrun.
- Next ready work: P16 exact-residual optimization or P32 coupled family; P04
  G9 remains at ~0.76 MB/step; P08/P12/P17/P19/P21/P23/P25/P27/P30/P35 are
  in progress.

Detailed queue and dependencies: [PLAN.md](PLAN.md).
