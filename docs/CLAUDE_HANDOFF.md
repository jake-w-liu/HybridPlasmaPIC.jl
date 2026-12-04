# HybridPlasmaPIC continuation handoff

Snapshot from December 4, 2026, Taipei time. Continue the versioned P00–P43
simulator scope. Use the [package tracker](OPENCODE_PACKAGE_STATUS.md) for the
44-package chart and the [milestone tracker](OPENCODE_ACCEPTANCE_TRACKER.md)
for the 79 original requirements. The [package plan](OPENCODE_IMPLEMENTATION_HANDOFF.md)
defines closure criteria and dependencies. These documents own status and scope.

## Recover the staged source

The working source is pinned at `refs/archive/hpic-claude-handoff-20261204` in
the primary repository’s Git object store. A transferable Git bundle is at
`PlasmaWorkspace/HybridPlasmaPIC-audit-evidence/2026-12-04/hpic-claude-handoff.bundle`.
The bundle requires the published `454b7df2f0f36c0a0eb3dcab039745839863288e` commit.
From the primary checkout, confirm and inspect the saved tip before editing.

```bash
git show -s --format='%H %s' refs/archive/hpic-claude-handoff-20261204
git log --oneline 454b7df2..refs/archive/hpic-claude-handoff-20261204
git diff --stat 454b7df2..refs/archive/hpic-claude-handoff-20261204
```

Use a fresh detached worktree off the pinned commit. A clone with only the
published head can import the saved ref with `git fetch /path/to/hpic-claude-handoff.bundle refs/archive/hpic-claude-handoff-20261204:refs/archive/hpic-claude-handoff-20261204`.
The primary checkout remains on `main`. Never reset or remove a checkout with
unique changes. [Workspace recovery procedure](IMPLEMENTATION_WORKFLOW.md#workspace-consolidation)

## Published and staged revision boundaries

| Revision | Evidence and next action |
|---|---|
| `main` at `454b7df2` | Its exact candidate passed 41/41 qualification jobs before publication. Read the separate automatic main run for its current outcome. [Qualification](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47242571150) · [Main CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47256842189) |
| `11cf5dcb` | Earlier exact qualification candidate for the restart sharding and a subset of source changes. The full 45-job run started before the source-only instruction. Its result applies to this commit. [Candidate CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47257327995) |
| `001df093` source snapshot | Synthetic `aba011c6` provided minimum/latest compiler checks and a formatter artifact for the corresponding source tree. The archive ref is `refs/archive/hpic-r41-annulus-pressure-reservoirs-and-device-tsc-20261204`. Follow the real integration ancestry from the handoff ref. [Source checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47257904873) · [Formatter artifact](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47257909534) |

The source-only implementation batch after that snapshot includes native
diagonal heat conduction and CUDA MPI TSC, adaptive Yee selective capture,
implicit Hall advection and Ohmic heating, fixed-charge implicit Yee, open
Hall relaxing thermal baths, full-time EMPIC Coulomb with fixed charge sources,
tensor heat-flux limiting, and variable native-pencil collisional ES and EM.
The package tracker records their implementation commits and next checks.
This batch has source review and Git whitespace verification. Numerical,
compiler, device, MPI, restart, and resource results still need the
corresponding execution.

## Remaining implementation queue

| Packages | Next source work and acceptance evidence |
|---|---|
| P03, P08, P10–P11, P39 | Expand native decomposition, collision schedules, and source growth across layouts and devices. Verify canonical global IDs and cells, no RNG drift on rank changes, rollback, and measured multi-node scaling. |
| P05–P07 | Finish moving and wider material boundaries, absorber spectra, grouped contacts, scheduled species, and production boundary/backend composition. Verify charge and work at contact, reflection/transmission, late rollback, and restart. |
| P13–P15 | Expand resident CUDA and Metal families, geometries, and multi-GPU phase and source transfers. Use the target hardware for current, Gauss, restart, rollback, and end-to-end scaling. |
| P16–P18, P30–P31 | Finish implicit orbit and geometry intersections plus true-error control, source scheduling, and boundaries/backends. Verify nonlinear and assembled residuals, independent amplification and error, failure reuse, original restart, and measured cost at matched error. |
| P20, P22–P24 | Finish annular axis/equilibrium and imported geometry, wider kinetic EM gyrokinetics, adaptive material/operator integration, thermal pressure feedback, and local subcycling. Verify geometry and adjoints, field and particle constraints, remesh work, boundaries, and restart. |
| P25 | Complete the pinned kinetic wave matrix and independent reference inputs. Freeze physical parameters, fit windows, uncertainty and refinement before accepting trends or tolerances. |
| P33–P34 | Finish open cold-front, inertia, and material transport and their native/device composition. Verify pressure and thermal work, physical boundary response, source phase, restart, and scale. |
| P36–P38, P40–P41 | Finish stateful reaction/RF feedback, moving charged trajectories and neutral coupling, higher-order source laws, and nonperiodic tensor heat and finite electron dynamics. Verify independently derived rates, momentum, energy, charge, RNG or source replay, and timestep refinement. |

P09, P12, P19, P21, P26–P28, P32 and P35 are at their next qualification gate.
P02, P04 and P29 have scoped science results and remaining qualification.
Close P42 with a fresh independent audit and measured optimization. Close P43
with the exact final compatibility matrix, release and docs. The package plan
lists applicable G1–G10 gates for each package.

## Execution and publication

1. Finish the remaining implementation pass using source review. Keep Julia,
   tests, builds, formatters and numerical work off the shared machine. Use
   independent worktrees for sizeable nonoverlapping assignments.
2. After the source pass, qualify the exact combined tree on GitHub using
   minimum Julia 1.12 and latest stable. Start with the existing essential
   suites. Add an essential regression or independent oracle when the current
   suite cannot discriminate the requested behavior. Read full raw job logs
   and preserve failed evidence and existing gates.
3. After the exact proposed commit passes the full matrix, fast-forward
   `main` and verify that its automatic CI run also passes. Allow that run to
   appear before dispatching anything against the same ref and SHA. Treat a
   blocked billing or runner gate as such only when GitHub provides evidence.
4. Retire the two temporary GitHub qualification refs after their accepted
   content and evidence are preserved. Finish with clean local and GitHub
   `main`, one normal branch, the paper sources intact and documented recovery
   for unique workspace material.

The [audit tracker](DEEP_DEBUG_TRACKER.md) records the verified runs, fixes and
workspace receipts. Historical Markdown records sit in the
[handoff archive](../handoff/history/README.md). The original November packet
remains frozen. [Frozen handoff](../handoff/2026-11-09/README.md)
