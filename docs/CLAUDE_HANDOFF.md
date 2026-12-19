# HybridPlasmaPIC.jl handoff for Claude Code

**Assignment for Claude Code** — Finish every outstanding implementation,
qualification, repair and optimization on GitHub `main`. Work through P02–P43
and all 55 open milestones. Recheck earlier acceptances against the final tree.
Continue past the first green run. If a required runner or reference is
unavailable, record the missing evidence and continue every independent task.

The [44-package chart](OPENCODE_PACKAGE_STATUS.md#summary) groups work by
the next step. Only P00 and P01 have passed all applicable gates. A zero
implementation queue means the tracked scopes have source or campaign tools.
Compare every [package deliverable](OPENCODE_IMPLEMENTATION_HANDOFF.md#packages)
and [original milestone](OPENCODE_ACCEPTANCE_TRACKER.md#milestones) with the
actual production path. Reopen and implement anything missing, including
unsupported combinations the plan promises. The 23 legacy checks and M007
need separate evidence in the final review.

## First checks

```sh
git status --short --branch
git fetch origin main
git rev-list --left-right --count HEAD...origin/main
git ls-remote --heads origin
gh run list --commit "$(git rev-parse origin/main)" --limit 12
```

Preserve local work. If a clean `main` is behind and has no local commits,
run `git merge --ff-only origin/main`. For a failure, read the completed job
with `gh api 'repos/{owner}/{repo}/actions/jobs/JOB_ID/logs'` after replacing
`JOB_ID` with its numeric ID. Compare the failing SHA with `origin/main`.
Check the [defect tracker](DEEP_DEBUG_TRACKER.md#open-defects)
before starting a new repair. NUM-001 tracks the upstream MPFR issue.
The threaded radiation check covers only its package workaround.
For PIC-005, the [isolated EMPIC measurements](EMPIC_SPECIES_IMPLEMENTATION.md#cancellation-in-the-range-fallback)
cover eight mixed-mode comparisons. [All 34 complete coupled calls passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50446859145)
at `0132ba74`. Check earlier checkpoint replay separately.
ENERGY-004 passed [614 distinct profiles across two revisions](EVOLVING_ELECTRONS.md#energy-budget-measurements).
Repeat the five matrices on the release revision with the existing
allocation, timing and value checks.

## Where to start

1. **P02, M013.** [Collision timings and seeded comparisons](LOCAL_COULOMB.md#serial-resource-campaign)
   passed. Extend [the peak driver](../benchmark/collision_peak_memory.jl)
   to compare `143f2892` and the candidate on the same runner. Run all 18
   precision and workload pairs with each storage policy in fresh processes.
   Record warm and final RSS, seeds, runner and revision. Keep the existing
   no-regression gates. Reuse versus default within one revision cannot settle
   a change between revisions.
2. **P06, M020.** [Eight normal cases passed](../benchmark/yee_layer_characterization/README.md#normal-incidence-results).
   The fine CPML grid had more return than the baseline. Check resolution,
   taper and reference padding independently. Run oblique and corner cases
   individually with the workflow below. Inspect spectra, late return,
   reference leakage, bare PEC controls, overlap and field and material budgets.
   Then check prescribed current, plasma exits and inflow, newborn crossings,
   Gauss and charge balance, rollback and restart with live memories.
3. **P25–P28.** Execute [validation cases](../validation/README.md) 36–38
   with pinned normalization and held-out observables. Report [error-matched costs](../validation/ERROR_MATCHED_CAMPAIGN.md)
   with uncertainties and failed trials.
4. **P40–P41.** Extend the [serial tensor reference](FACE_FLUX_LIMITED_ELECTRON_CONDUCTION.md#joint-tensor-reference)
   to remaining closures and boundaries. Check warm and cold ion heat,
   signed impulse, entropy, dispersion and tensor work independently.

```sh
gh workflow run implementation-essentials.yml --ref main -f suite=yee-layers -f layer_case=oblique-cpml-te
```

## Complete every workstream

Use each [package row](OPENCODE_PACKAGE_STATUS.md#packages) as a checklist.
Follow the [dependencies and parallel assignments](OPENCODE_IMPLEMENTATION_HANDOFF.md#working-order-and-parallel-lanes).
Resolve missing production paths first, then run focused hosted checks.
Fix any confirmed CI regression as soon as it appears.

| Packages | Work to cover before closing the rows |
| --- | --- |
| P02–P03, P35–P39 | Collision statistics and resources, reaction growth and IDs, thermal and stochastic source accuracy, RF, ray and radiation feedback, RNG replay and rollback across ranks and devices |
| P04–P07, P32–P34 | Deposition cost, material impacts and sheaths, absorbers, inflow, subcycling, open Hall shock convergence, pressure, inertia, energy and boundary work through migration and restart |
| P08–P15 | Active and inactive ranks, alternative layouts, halos and repartition, physical 2/4/8-rank runs, CUDA, Metal, multi-device and multi-node execution, failure recovery and scaling |
| P16–P18 | Nonlinear residuals, preconditioner benefit at fixed error, dispersion, transport, walls, nonuniform metrics and threaded replay |
| P19–P24 | Curved geometry and equilibria, gyrokinetic transport and separatrices, adaptive interfaces, material and mesh work, multirate fields and particles, regrid and restart |
| P25–P28 | Independent references, published profiles, normalization, uncertainty and whole-run costs at matched error |
| P29–P31 | Species shapes, schedules, controller error estimates, source phases and boundary crossings through changed layouts and fresh-process replay |
| P40–P41 | Limited heat, drag, inertia and tensor work across closures, geometries, backends and restarts |
| P42–P43 | Independent final audit, performance evidence, compatibility, documentation and accepted release |

## Deep-debug and optimization loop

Run a fresh whole-code audit. Use `deep-debug` if installed. Follow this
loop even when the skill is unavailable.

1. Rebuild coverage from the current tree. Map [F01–F37 and their variants](OPENCODE_SUPPORT_MATRIX.md)
   to public entries, callers, internal kernels, extensions, dependencies,
   IO, failure paths and CI. In the [defect tracker](DEEP_DEBUG_TRACKER.md)
   record the revision, scope, evidence and open gaps for physics, software
   correctness, memory and performance. Explain each inapplicable dimension.
2. Trace units, signs, staggering, invariants, extreme values, ownership,
   synchronization, resource lifetime and transaction boundaries. For each
   candidate record expected and observed behavior, the exact path and a
   falsifiable check. Confirm it with a trace, proof, reproducer, profile or
   independent reference. Keep hypotheses separate with the test that settles them.
3. Fix the canonical owner and all affected callers. Recheck **correctness**
   against the witness, independent oracle and nearby limits, **robustness**
   under realistic failures, contention, rollback and cleanup, and **completeness**
   from construction through evolution, diagnostics, save, fresh restore and
   continuation. Use existing controls and add only essential discriminators.
4. Profile complete operations before editing hotspots. Freeze inputs, seeds,
   error targets, hardware and budgets. Pair parent and candidate runs for
   setup, evolution, diagnostics and IO. Measure wall time, allocations, peak
   memory, transfers, synchronization and scaling. Address regressions and
   repeat until the documented performance targets pass. Keep all raw samples.
5. After each fix repeat from another entry point. After the last change
   conduct an independent full pass starting from consumers and saved states.
   A new confirmed bug restarts the repair and verification loop. Report
   “no new confirmed defects” only with the audited revision, scope and gaps.
   State measured gains and remaining limits. Avoid universal speed or bug claims.

## Qualification and publication

- Use Julia 1.13 or later on GitHub. Keep Julia, tests, benchmarks, parsers,
  formatters, MPI and device jobs off the shared development machine.
  Review source and callers before pushing. Keep all assertions, resource
  limits, Aqua checks and the [JET cap](../test/test_jet.jl). Read the full
  JET report trees. Investigate any new findings even below the cap.
- Assign one writer per path. The integration lead owns shared exports,
  dependencies, IO codecs, workflow files, test registration and global docs.
  Commit each change with its evidence and push to `main`. Preserve original
  authorship. For Codex contributions use
  `Co-authored-by: Codex <267193182+codex@users.noreply.github.com>`.
- Use [focused hosted checks](CI.md) and retain revision, resolved dependencies,
  hardware, measurements and log links. Update the package row, model guide,
  [support matrix](OPENCODE_SUPPORT_MATRIX.md) and milestones together.
  Reopen missing implementations. Mark a package complete only after the
  applicable [G1–G10 gates](OPENCODE_IMPLEMENTATION_HANDOFF.md#acceptance-contract-for-every-package) pass.
- **P42** requires a fresh independent review after the last source edit.
  Cover weighted cancellation per cell across shapes and weights, exact
  fallback costs across the exponent range and transfers on real devices.
  **P43** requires all 79 milestones, compatibility and migration evidence,
  and all 28 [CI jobs](CI.md#main-workflow) passing on the published SHA.
- Verify a clean checkout and matching local and remote `main`. Report the
  [five-row package chart](OPENCODE_PACKAGE_STATUS.md#summary) with counts
  and percentages, milestone totals, checks, measured costs and remaining
  risks. Keep a required hardware or data gap open until it has evidence.

## Preserve other work

The December 15 cleanup pinned 79 retired tips under
`refs/archive/hpic-cleanup/20261215/`. The 238 remaining detached worktrees
included 213 with changes, 10 with ignored files and 15 with integration
differences. Inventory them again before any moves. Refs preserve commits
only. Keep unique files, the [paper benchmarks](../benchmark/tps_papers/README.md),
the [staging archive](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/tree/archive/staged-limited-heat-and-em-pairs-20261204)
and the [frozen November packet](../handoff/2026-11-09/README.md) intact.
Keep `main` as the sole branch. Never signal a process without proof that
you launched it for this task in the current session.
