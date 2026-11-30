# Execution plan — P00–P43

This plan follows the frozen handoff; the [acceptance tracker](docs/OPENCODE_ACCEPTANCE_TRACKER.md)
owns the 79 milestone rows and [package status](docs/OPENCODE_PACKAGE_STATUS.md)
owns live package state. Dependencies come from `docs/OPENCODE_IMPLEMENTATION_HANDOFF.md`.

## Phase structure

| Phase | Packages | Exit criterion |
|---|---|---|
| 0. Baseline | P00, P01 | Clean isolated checkout, frozen hashes, exact-head CI green |
| 1. Ready serial slices | P02, P04, P08, P12, P16, P19, P21, P23, P29, P30, P32, P35, P40 | Each applicable G1–G10 gate closed |
| 2. Coupled families | P03, P05, P06, P09, P13, P17, P18, P20, P22, P24, P31, P33, P36–P38, P41 | Dependencies accepted; coupled evolution/restart/science verified |
| 3. Backend and scale | P07, P10, P11, P14, P15, P34, P39 | Real ranks/devices/multi-node evidence |
| 4. Validation | P25–P28 | Pinned independent references and matched cost/accuracy |
| 5. Closure | P42, P43 | Fresh whole-code audit, compatibility matrix, docs/release |

## Package queue

Status values follow `docs/OPENCODE_PACKAGE_STATUS.md`; update both on every
accepted slice.

| Package | Status | Depends on | Next gate |
|---|---|---|---|
| P00 Freeze and reconcile | in progress | — | Verify packet hashes/refs, preserve dirty primary, finish support matrix |
| P01 CI/compiler regressions | complete | P00 | Exact-head green at `3d35fa3`/`8644e7f` |
| P02 Serial collision resources | open | P01 | Independent rate/statistics + resource campaign |
| P03 Rank/device collisions | open | P02, P08, P13 | Real-rank/device pairing |
| P04 Bounded Yee families | open | P01 | Cavity/trajectory/work/event acceptance |
| P05 General material boundaries | open | P04 | D2/3 faces/edges/corners, repeated events |
| P06 Absorbers/open coupling | open | P04, P05 | Reflection spectra, corners, plasma exits |
| P07 Nonperiodic production | open | P05, P06, P10, P14, P31 | Composed species/restart/backend |
| P08 Distributed layout | open | P01 | Owned/ghost layout, unequal/empty partitions |
| P09 Pencil solver lifecycles | open | P08 | Production families/restart |
| P10 Broader distributed families | open | P09, P35 | ES/EM/full-Hall/collisions |
| P11 Repartition and scaling | open | P09, P10 | Changed layout/rank, multi-node |
| P12 GPU primitive contracts | open | P01 | Actual device kernels/range/failure |
| P13 Resident first solvers | open | P12 | Complete device lifecycle |
| P14 Resident physics families | open | P13, P35 | Closures/collections/ES/EM |
| P15 Multi-GPU | open | P11, P14 | Device/RNG ownership, migration |
| P16 Implicit audit/common owner | open | P01 | Residual/amplification/system acceptance |
| P17 Coupled implicit hybrid | open | P16 | Independent nonlinear/order/restart/science |
| P18 Coupled implicit EM | open | P16, P04 | D2/3, boundaries, relativity, backends |
| P19 Shear/toroidal annulus | open | P01 | Weighted adjoint, boundary work, resources |
| P20 Full curvilinear/toroidal | open | P19, P05 | Axis/material/equilibria/imports |
| P21 Slab gyrokinetics | open | P01 | Collective mode/FLR/free-energy science |
| P22 Broader gyrokinetics | open | P21, P20, P35 | Geometry/collision/kinetic-EM |
| P23 Adaptive ES boundaries | in progress | P01 | Material/electrode/mixed-axis, refinement, resources |
| P24 Adaptive hybrid/EM/subcycling | open | P23, P17, P18, P35 | Hybrid/EM AMR, subcycling, devices |
| P25 Pinned refs/wave matrix | open | P01 | Production oblique/kinetic/thermal/EM + uncertainty |
| P26 Nonlinear profiles/datasets | open | P25, P32 | Matched datasets/builds, full profiles |
| P27 Cross-family validation | open | P04, P09, P19, P21, P23, P35 | Independent bounded EM/collision/GK/geometry/AMR |
| P28 Error-matched effectiveness | open | P25, P26, P27, P02 | Frozen comparative campaign |
| P29 Species/schedules/IO | open | P01 | Full deadline/failure/raw-archive acceptance |
| P30 Coupled controller | in progress | P29 | NGP jump, true error/effectivity, replay, science |
| P31 Schedule/source/boundary/backend | open | P30, P35, P05, P09, P14 | Intersection matrix |
| P32 Full-Hall open shock | open | P01 | Physical boundary regime, sweeps |
| P33 Open pressure/transport/inertia | open | P32, P40, P41 | Coupled pressure/source diagnostics |
| P34 Open shocks distributed/device | open | P33, P10, P14 | Multidimensional distributed recovery |
| P35 Composed sources/thermal/CGL | open | P01, P02 | Exact-head CGL/thermal energy/entropy/resources |
| P36 Reaction growth/namespaces | open | P35, P29 | Complete reaction/neutral/growth |
| P37 Variable/higher-order source | open | P35, P36, P17 | Order/retry/restart |
| P38 Accounted RF/ray/radiation | open | P36, P35 | Reservoir/coupling/restart |
| P39 Rank/device sources/RNG growth | open | P03, P10, P14, P36–P38 | Distributed/device stochastic composition |
| P40 Limited/state-dependent/anisotropic conduction | open | P01, P35 | Approve design, implement, validate |
| P41 Full drag/inertia/tensors | open | P35, P40, P17 | Coupled tensor transport |
| P42 Whole-code audit/optimization | open | P01–P41 | Fresh independent audit |
| P43 Compatibility/docs/release | open | P42 | Final matrix and publication |

## Per-package procedure

1. **Freeze:** parent SHA, dependencies, inputs/RNG, environment, pre-edit contract.
2. **Reproduce/derive:** independent oracle or failing witness before editing.
3. **Review:** canonical owner, every caller, constructor, diagnostic, checkpoint.
4. **Patch:** smallest complete change; no stubs, silent fallbacks or host shortcuts.
5. **Local/focused:** targeted suite plus at least three wrong-method discriminators.
6. **Remote focused:** exact-head `Implementation essentials` suite on 1.12.7 and
   latest stable; retain raw logs.
7. **Neighbors/full:** affected groups, formatting, JET, Aqua, MPI, CUDA host.
8. **Accept:** update package/milestone rows with exact evidence; commit; push.
9. **Main:** fast-forward only after the exact source revision is green.

## Hardware and external gates

P11 multi-node, P12–P15 real GPU/multi-GPU and P25–P28 independent references
cannot be replaced by emulation. They remain pending until the actual device,
allocation or dataset is available and the run is recorded. The implementation
and host-side controls can proceed in parallel, but the package stays open.

## Evidence

Store exact commands, SHAs, workflow/job URLs, runtime versions, ranks/devices,
raw logs/artifacts and reviewer dispositions under `docs/` and the existing
handoff evidence tree. Do not delete failed candidates.
