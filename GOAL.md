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
| Current work | Main `c1a700c` green; Yee 61%, P16 13.5%, P32 operator/face-work/upstream accepted; P04 G9 0.76 MB/step |
| Hardware | CI covers 2/4/8-rank MPI and CUDA host loads; real devices and multi-node remain separate gates |

## Execution log

| Date | Item | Evidence | State |
|---|---|---|---|
| 2026-11-30 | Fast-forwarded `main` to `8644e7f` | `git push`; 29/29 exact-SHA CI run 42832925198 | done |
| 2026-11-30 | CGL direct-restore mismatch root cause | test fixture closure alias; `st === reference` proven; local test 17/17 | fixed locally, remote pending |

## In-flight state (2026-12-01)

- `main` is `c1a700c`; the merged P16+Yee tree passed exact-head run
  `46517282521` **29/29** at `82a2fa1`. The P16 residual-hoist run
  `46537275588` passed 28/29 with only the formatter failing; the exact
  generated patch was applied and `main` fast-forwarded. It includes the Yee
  deposition optimization (61%), the P16 Jacobian cache and residual hoist
  (6,373,488 -> 5,510,496 bytes, 13.5% total), validation fixes and formatter
  patches.
- P16 remains `in progress`: exact residual conversions still dominate the
  5.51 MB/step cost. `76f7f83` now exercises real `max_linear`/`max_backtrack`
  failures with intact public state and successful smaller-dt reuse (28 checks);
  true residual/scaling/Jv/GMRES budgets, the timestep advisory and further
  FFT/Krylov work remain open.
- Field-square branch `goal/field-square-20261201` tip `10f8aca` adds an exact
  Float64 field-square bin path: a 1024-value energy sum drops from ~959 KB to
  ~2.5 KB, with 29 permanent exactness checks. The first run caught an
  empty-`Tuple{}` method ambiguity; the vararg signature now requires at least
  one array, `detect_ambiguities` is 0 and the previously failing energy tests
  pass. Combined exact-head run `46656883440` at `aea13be` passed 29/29 and
  `main` is now `aea13be`. P04 G9 remains open at the whole-step level.
- P32 is `in progress`: commits `e3c1008`/`7e26725` on `main` add independent
  D2/3 Float32/64 SBP-adjoint, div-curl, curl-grad and exact
  power/current/Poynting face-work checks (22/22). The first slice passed 29/29;
  the face-work run `46569194078` passed 28/29 with only the formatter failing,
  fixed with the exact artifact. The uniform upstream equilibrium control
  (J=0, rate=0, zero ledger residual) passes 16/16; exact-head run
  `46583509742` passed 29/29 and is on `main` at `c1a700c`. Existing open-Hall
  essentials pass 34/34. The first zero-source SAT pulse test was rejected at
  the density/moment floor, but that was a no-replenishment/`max_births=3` setup
  error; with the standard reservoir and `max_births=32`, the nonzero-SAT
  damping control passes 16/16 (negative SAT work, reduced |B_z|, births,
  finite density). Exact-head run `46637258750` is now **29/29 green** at
  `521aa4f` after the group-1 rerun; the earlier failure was the
  non-reproducible 736-byte Whistler BigInt allocation flake. The new 2D
  width/amplitude sweep passes 16/16 and is accepted on `main` at `aea13be`
  via combined run `46656883440` (29/29). The random
  D3 sweep is rejected because the Float64 RHS has an unavoidable null-space
  component: exact projection gives 1.44e-26 against a 2.25e-32 gate, so no
  solver can pass it. MINRES-QLP's ill-conditioning status is a symptom of the
  same rank deficiency; the 3D physical regime remains unresolved.
  The full reflection/distance/mesh/time regime,
  pressure/free-energy ledgers, reservoir/birth phase, bounded time control and
  full RNG/controller restart remain open.
- `main` is `1883ba6`; exact-head run `46765333144` passed **29/29**. It merges
  the P19 zero-inflow pressure-reservoir SAT gate (5 checks; standalone run
  `46753583782` also 29/29 at `a1f5fd6`) with the collision timing/allocation
  benchmark and the P16/P02 trees. G9 predeclared baseline at `1883ba6`
  (`benchmark/yee_coupled_steps.jl`, `acceptance=false`): longitudinal
  8-cell/2-particle Float64 492,552 B per two steps; EM zero-B 3,172,104 B and
  nonzero-B 5,102,456 B per two steps; peak memory still `:unmeasured`. Raw
  log `audit-evidence/2026-12-02/yee-g9-baseline-1883ba6.log`. A paired
  baseline run at `8644e7f` exposed a Float64 nonzero-B EM regression
  (3.91 MB -> 5.10 MB); branch `goal/p04-fieldsq-zero-20261202` (`1c832d7`)
  skips exact zeros in the fast path and restores 1.33 MB, below baseline;
  paired 10k-step peak deltas are 0.623/0.917/1.050 GB versus the baseline
  0.797/1.081/1.443 GB. Exact-head run `46890651871` is queued. Branch
  `goal/p19-sat-20261202` (`7a3d153`) added the exact normal-trace freeze gate
  (4 checks); run `46787815801` passed 29/29 and `main` is `7a3d153`. Branch
  `goal/p04-peak-20261202` (`f3fba9a`) adds the fresh-process Yee peak-memory
  observation (10k-step deltas 0.53/1.09/2.74 GB, allocator high-water; not a
  leak proof); exact-head run `46798933951` passed 29/29 and `main` is
  `f3fba9a`. This
  adds the P02 BGK/MCC and ionization resource baselines on top of the previous
  `531997b` tree. The
  accepted tree adds the P16 fresh-final-residual test, P32 exact uniform
  `E=-u×B`, the P19 weighted adjoint/boundary/equilibrium/rollback/Jacobian
  gates, and the P02 Coulomb complete-call resource baseline. The next branch
  `goal/next-20261201` contained these slices: P16 fresh final-residual reproduction (8 checks),
  P32 exact uniform `E=-u×B` (12 checks), the P19 annulus weighted adjoint
  plus SBP boundary work (2+2 checks), the P19 Float64 vacuum-flux equilibrium
  (4 checks; Float32 is rejected by the documented Ohm source-risk range
  policy and is not claimed), the map-Jacobian orientation and Float32
  rejection transaction, and the P02 Coulomb complete-call resource baseline
  (0 B with reused scratch at 101–10,001 particles; default scratch capped at
  64 B/particle), plus the BGK/MCC equivalents on
  `goal/p02-resources-20261202` (16 checks, same 0 B/64 B-per-particle
  baselines) and an ionization growth/zero-rate baseline (6 checks). A mapped uniform Cartesian field reconstructs to roundoff but
  is rejected by the discrete divergence gate (0.0742 vs 2.31e-6 Float64), so
  admissible mapped uniform fields remain open. The follow-up
  `goal/p02-resources-20261202` adds the BGK/MCC resource baselines with
  final head `aaa4cde` passed exact-head run `46706457560` (29/29) and is on
  `main`.
- Validation: quick matrix 20/20 with test extras; cases 18–20, 24–26, 29–35
  pass locally. Case 26's stable-dt cold gradient is 7.939 vs Hellinger ≈13 and
  remains informational; only external cases 27/28 are unrun.
- Next ready work: P16 amplification/timestep advisory and residual-scaling
  acceptance; P04 G9 paired acceptance targets/transport (the measured
  baseline and peak observation exist); P19 pressure positivity/restart
  breadth and admissible mapped uniform fields (the continuous uniform field
  fails the discrete divergence gate); P02 production workload and per-case
  peak-memory acceptance; P32 D3 physical regime (RHS null-space floor);
  P08/P12/P17/P21/P23/P25/P27/P35 remain in progress. P30 branch
  `goal/p30-replay-20261202` (`fb29aef`) added a fresh-process controller
  replay with new FFT plans (2 checks, `isequal` full state); exact-head run
  `46817924881` passed 29/29 and `main` is `fb29aef`.

Detailed queue and dependencies: [PLAN.md](PLAN.md).
