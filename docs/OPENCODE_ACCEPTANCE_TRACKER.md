# OpenCode acceptance tracker

This tracker maps the 79 milestones of the original completeness roadmap
(commit `5aa6285`) to capability areas (CAP) and work packages. Each ID links to
the milestone's line in that pinned roadmap. The complete original wording,
with a SHA-256 per milestone, is frozen in
[ROADMAP_CROSSWALK.json](../handoff/2026-11-09/ROADMAP_CROSSWALK.json).

The checklist has **23 legacy checked, 17 complete and 39 open**. The 40
checked or complete rows represent 50.6% of the unweighted checklist.
[M007 passed on Julia 1.13.5](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49071554623),
the latest stable release on the minimum supported minor at that revision.

Related documents:

- [OPENCODE_PACKAGE_STATUS.md](OPENCODE_PACKAGE_STATUS.md): live status and
  evidence for the 44 work packages.
- [OPENCODE_IMPLEMENTATION_HANDOFF.md](OPENCODE_IMPLEMENTATION_HANDOFF.md):
  package definitions and the G1–G10 acceptance contract.
- [OPENCODE_SUPPORT_MATRIX.md](OPENCODE_SUPPORT_MATRIX.md): supported model and
  capability combinations.

## Status rules

- `legacy checked`: the milestone was checked in the original roadmap.
- `complete`: every applicable G1–G10 and package gate has passed.
- `open`: at least one required gate is missing.

A row changes status only with exact-source executable, scientific or resource
evidence. Missing evidence keeps the row open. N/A needs a physical or model
justification and cannot excuse a promised implementation that is missing.

The December 26 review reopened M034. The [CPU results](IMPLICIT_YEE_EM.md#package-gates)
cover the coupled Maxwell equations. The [original milestone](../handoff/2026-11-09/ROADMAP_CROSSWALK.json#L717)
also calls for domain ownership and device execution once the explicit
operators qualify. The [D1 CUDA implementation](CUDA_IMPLICIT_YEE_EM.md)
passed its periodic midpoint checks on one NVIDIA device. The
[distributed spectral solve](DISTRIBUTED_IMPLICIT_EM.md) passed on
2, 4 and 8 CPU ranks. Both the [pencil solver](DISTRIBUTED_IMPLICIT_EM.md#separating-time-mesh-and-particle-errors)
and [CUDA Yee solver](CUDA_IMPLICIT_YEE_EM.md#separating-particle-loading-from-time-and-mesh-errors)
have separate loading experiments. These are distinct discretizations.
Wider boundaries, compatibility, cost and distributed device checks remain open. M035 and M036 retain their original P19 mapping.
The [annulus](TOROIDAL_ANNULUS_HYBRID.md#package-gates) has a positive
inner radius. The separate [solid-axis model](TOROIDAL_SOLID_POISSON.md#live-ion-hall-hybrid-pic)
uses `ToroidalSolidGrid`. Neither result establishes all the requested
operators and evolution on [`ToroidalGrid`](../src/meshes/curvilinear_mesh.jl).

## Capability areas

| CAP | Area |
|---|---|
| SHARED | Completion contract shared by every slice |
| 001 | Spatially local interspecies collisions |
| 002 | Nonperiodic electromagnetic PIC |
| 003 | Domain-owned distributed stepping |
| 004 | Complete GPU-resident solvers |
| 005 | Nonlinear coupled implicit integration |
| 006A | Coupled toroidal/curvilinear plasma solver |
| 006B | Self-consistent gyrokinetic solver |
| 006C | Adaptive plasma hierarchy |
| 007 | Independent validation and comparative evidence |
| 008 | Arbitrary kinetic species in ES/EM |
| 009 | Full-Hall multidimensional open-boundary shocks |
| 010 | Composed sources, collisions and reproducible restart |
| 011 | Electron transport and complete energy accounting |
| FINAL | Progress and release evidence |

## Milestones

| ID | Status | CAP | Requirement (summary) | Packages |
|---|---|---|---|---|
| [M001](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L131) | open | SHARED | State equations, units, normalization, centering, admissible inputs, limits and conservation identities. | [all](OPENCODE_IMPLEMENTATION_HANDOFF.md#packages) |
| [M002](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L134) | open | SHARED | Name canonical owners and callers; keep constructors and checkpoint readers or migrate explicitly. | [all](OPENCODE_IMPLEMENTATION_HANDOFF.md#packages) |
| [M003](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L138) | open | SHARED | Freeze baseline source, dependencies, machine and inputs; keep failures; run wrong-patch challenges. | [all](OPENCODE_IMPLEMENTATION_HANDOFF.md#packages) |
| [M004](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L141) | open | SHARED | Exact/manufactured solutions, independent oracles, held-out invariants and separate refinement studies. | [all](OPENCODE_IMPLEMENTATION_HANDOFF.md#packages) |
| [M005](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L145) | open | SHARED | Invalid inputs, resource limits and I/O failure; define the commit point and rollback. | [all](OPENCODE_IMPLEMENTATION_HANDOFF.md#packages) |
| [M006](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L150) | open | SHARED | Restart equivalence, corrupted/versioned input, cleanup and same-environment reproducibility. | [all](OPENCODE_IMPLEMENTATION_HANDOFF.md#packages) |
| [M007](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L154) | complete | SHARED | Minimum-supported and latest Julia in exact-source environments; focused tests, Aqua and JET. | [all](OPENCODE_IMPLEMENTATION_HANDOFF.md#packages) |
| [M008](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L157) | open | SHARED | Real devices and ranks for hardware claims; skips, emulation and `COMM_SELF` do not count. | [all](OPENCODE_IMPLEMENTATION_HANDOFF.md#packages) |
| [M009](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L159) | open | SHARED | Fixed performance gates, then an independent whole-dataflow audit. | [all](OPENCODE_IMPLEMENTATION_HANDOFF.md#packages) |
| [M010](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L162) | open | SHARED | Update examples, support table, diagnostics and restart schema; green exact-revision GitHub matrix. | [all](OPENCODE_IMPLEMENTATION_HANDOFF.md#packages) |
| [M011](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L317) | legacy checked | 001 | Cell-local self/cross collision pairing for any species count, weights and occupancy. | [P02](OPENCODE_IMPLEMENTATION_HANDOFF.md#p02) |
| [M012](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L320) | legacy checked | 001 | Independent collision physics, conservation, isolation and fixed-RNG replay tests; allocation-free calls. | [P02](OPENCODE_IMPLEMENTATION_HANDOFF.md#p02) |
| [M013](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L323) | complete | 001 | Collision cost campaign at extreme occupancy, species imbalance and production workloads. | [P02](OPENCODE_IMPLEMENTATION_HANDOFF.md#p02) |
| [M014](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L325) | legacy checked | 001 | Fixed-step isothermal CPU collision composition with RNG and phase restart (via CAP-010). | [P35](OPENCODE_IMPLEMENTATION_HANDOFF.md#p35) |
| [M015](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L327) | legacy checked | 001 | Collisions composed with evolving-scalar, S1/S2 transport and S3b conduction electrons. | [P35](OPENCODE_IMPLEMENTATION_HANDOFF.md#p35) |
| [M016](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L333) | complete | 001 | Rank-distributed collisional ES and EM on 2, 4 and 8 CPU ranks with [canonical cells, physical rates and restart](DISTRIBUTED_COLLISION_OWNERSHIP.md#scope-of-the-m016-evidence). Device collision streams remain under CAP-004. | [P03](OPENCODE_IMPLEMENTATION_HANDOFF.md#p03) |
| [M017](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L356) | legacy checked | 002 | 002A: Maxwell vacuum/cavity, conducting walls, CFL contract, energy and Poynting diagnostics. | [P04](OPENCODE_IMPLEMENTATION_HANDOFF.md#p04) |
| [M018](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L361) | legacy checked | 002 | 002B prerequisite: closed longitudinal nodal CIC charge and path current impulse. | [P04](OPENCODE_IMPLEMENTATION_HANDOFF.md#p04) |
| [M019](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L370) | complete | 002 | 002B: bounded particle coupling with full-trajectory deposition, face crossings and wall charge. | [P05](OPENCODE_IMPLEMENTATION_HANDOFF.md#p05) |
| [M020](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L411) | complete | 002 | 002C: measured absorbing layers and accounted external field/particle injection. | [P06](OPENCODE_IMPLEMENTATION_HANDOFF.md#p06) |
| [M021](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L433) | open | 002 | 002D: relativistic/subcycled species, full restart, halos, device kernels, external comparisons. | [P07](OPENCODE_IMPLEMENTATION_HANDOFF.md#p07) |
| [M022](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L505) | complete | 003 | 003A: distributed layout with owned/ghost regions, communicator lifecycle and boundary ownership. | [P08](OPENCODE_IMPLEMENTATION_HANDOFF.md#p08) |
| [M023](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L509) | legacy checked | 003 | 003B: distributed FFT derivative, curl, Laplacian and projection in pencil layouts. | [P08](OPENCODE_IMPLEMENTATION_HANDOFF.md#p08) |
| [M024](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L519) | complete | 003 | 003C: distributed moments with one ghost summation and a full hybrid step. | [P09](OPENCODE_IMPLEMENTATION_HANDOFF.md#p09) |
| [M025](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L524) | complete | 003 | 003D: distributed ES/EM, full-Hall shock, collision and open-boundary families with restart. | [P10](OPENCODE_IMPLEMENTATION_HANDOFF.md#p10) |
| [M026](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L527) | open | 003 | 003E: multi-node strong/weak scaling, load imbalance and changed-layout restart. | [P11](OPENCODE_IMPLEMENTATION_HANDOFF.md#p11) |
| [M027](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L554) | open | 004 | 004A: GPU kernel contracts audited on real hardware, including edge cases and rollback. [NVIDIA motion](CUDA_CARTESIAN_HYBRID.md#device-motion-and-reductions), [sorting and growth](CUDA_ELECTROSTATIC.md#sorting-and-growth-at-block-boundaries) and [transfers](CUDA_HYBRID_COST.md) have scoped evidence. Physical Apple hardware remains outstanding. | [P12](OPENCODE_IMPLEMENTATION_HANDOFF.md#p12) |
| [M028](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L560) | complete | 004 | 004B: [one complete periodic hybrid path](CUDA_HYBRID.md#m028-acceptance-on-one-nvidia-device). D1 Float64 isothermal CIC on the RTX PRO 4000 passed G1–G10 at `7da6b5fc`. Only scalar and status traffic crosses the host boundary during steps. P13 retains its broader scope. | [P13](OPENCODE_IMPLEMENTATION_HANDOFF.md#p13) |
| [M029](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L565) | open | 004 | 004C: GPU-resident closures, collections, CAM-CL, ES/EM, collisions and boundaries. | [P14](OPENCODE_IMPLEMENTATION_HANDOFF.md#p14) |
| [M030](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L568) | open | 004 | 004D: multi-GPU with CAP-003 ownership, device RNG, migration and restart. | [P15](OPENCODE_IMPLEMENTATION_HANDOFF.md#p15) |
| [M031](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L601) | complete | 005 | 005A: audit implicit-labelled paths, including the frozen-moment CN shock solve. | [P16](OPENCODE_IMPLEMENTATION_HANDOFF.md#p16) |
| [M032](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L609) | complete | 005 | 005B: implicit residuals, tolerances, bounded Newton/GMRES budgets and private candidates. | [P16](OPENCODE_IMPLEMENTATION_HANDOFF.md#p16) |
| [M033](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L616) | complete | 005 | 005C: coupled implicit hybrid for periodic isothermal CPU collections. | [P17](OPENCODE_IMPLEMENTATION_HANDOFF.md#p17) |
| [M034](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L635) | open | 005 | 005D: coupled implicit Maxwell and charge-current equations, compatible boundaries, domain ownership and device execution. | [P18](OPENCODE_IMPLEMENTATION_HANDOFF.md#p18) |
| [M035](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L682) | open | 006A | 006A: curvilinear coordinates, Jacobian-weighted densities, regularity and compatible field solve. | [P19](OPENCODE_IMPLEMENTATION_HANDOFF.md#p19) |
| [M036](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L686) | open | 006A | 006A: geometry-aware deposit/gather with a discrete work identity on `ToroidalGrid`. | [P19](OPENCODE_IMPLEMENTATION_HANDOFF.md#p19) |
| [M037](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L689) | open | 006A | 006A: equilibrium loading, boundaries, restart and volume-weighted diagnostics; then ranks/devices. | [P20](OPENCODE_IMPLEMENTATION_HANDOFF.md#p20) |
| [M038](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L716) | legacy checked | 006B | 006B: choose and document the gyrokinetic model (first slice: ES ions, adiabatic electrons). | [P21](OPENCODE_IMPLEMENTATION_HANDOFF.md#p21) |
| [M039](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L726) | complete | 006B | 006B: gyrokinetic markers, gyroaveraged deposition and quasineutrality/polarization field equation. | [P21](OPENCODE_IMPLEMENTATION_HANDOFF.md#p21) |
| [M040](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L730) | open | 006B | 006B: gyrokinetic geometry, collisions, restart, kinetic electrons and EM potentials. | [P22](OPENCODE_IMPLEMENTATION_HANDOFF.md#p22) |
| [M041](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L785) | complete | 006C | 006C: owned patch hierarchy with ghost regions, refinement ratios, tagging and regridding. | [P23](OPENCODE_IMPLEMENTATION_HANDOFF.md#p23) |
| [M042](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L788) | complete | 006C | 006C: static hierarchy with electrostatic PIC, then moving refinement and conservative remap. | [P23](OPENCODE_IMPLEMENTATION_HANDOFF.md#p23) |
| [M043](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L792) | open | 006C | 006C: adaptive hybrid/EM synchronization and subcycling, then distributed and device storage. | [P24](OPENCODE_IMPLEMENTATION_HANDOFF.md#p24) |
| [M044](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L814) | legacy checked | 007 | 007A: pinned NHDS/Hybrid-VPIC references with builds, inputs, checksums and raw outputs. | [P25](OPENCODE_IMPLEMENTATION_HANDOFF.md#p25) |
| [M045](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L824) | complete | 007 | 007B: production dispersion measured from initialized hybrid/Hall/EM time series. | [P25](OPENCODE_IMPLEMENTATION_HANDOFF.md#p25) |
| [M046](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L842) | open | 007 | 007C: matched nonlinear shock profiles and time statistics against references. | [P26](OPENCODE_IMPLEMENTATION_HANDOFF.md#p26) |
| [M047](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L847) | open | 007 | 007D: independent benchmarks for bounded EM, collisions, toroidal/gyrokinetic and AMR. | [P27](OPENCODE_IMPLEMENTATION_HANDOFF.md#p27) |
| [M048](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L853) | open | 007 | 007E: fair cost/accuracy campaigns on pinned hardware with raw measurements. | [P28](OPENCODE_IMPLEMENTATION_HANDOFF.md#p28) |
| [M049](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L885) | legacy checked | 008 | ES species collections, shared Poisson source and conservation diagnostics. | [P29](OPENCODE_IMPLEMENTATION_HANDOFF.md#p29) |
| [M050](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L886) | legacy checked | 008 | Synchronous CPU EM species collections with charge-conserving currents and restart. | [P29](OPENCODE_IMPLEMENTATION_HANDOFF.md#p29) |
| [M051](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L893) | legacy checked | 008 | Specialized EMPIC1D synchronous species collections with their own persistence. | [P29](OPENCODE_IMPLEMENTATION_HANDOFF.md#p29) |
| [M052](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L900) | open | 008 | Per-species integer subcycling schedules (specialized S2, generic D1–3) with restart. | [P29](OPENCODE_IMPLEMENTATION_HANDOFF.md#p29), [P30](OPENCODE_IMPLEMENTATION_HANDOFF.md#p30), [P31](OPENCODE_IMPLEMENTATION_HANDOFF.md#p31) |
| [M053](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L913) | open | 008 | EM collection checkpoint/archive with schedule phase; extend to CAP-001 to CAP-004. | [P29](OPENCODE_IMPLEMENTATION_HANDOFF.md#p29), [P30](OPENCODE_IMPLEMENTATION_HANDOFF.md#p30) |
| [M054](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L953) | open | 009 | Full-Hall Hall/pressure/inertia terms, mixed operators and timestep/implicit control. | [P32](OPENCODE_IMPLEMENTATION_HANDOFF.md#p32), [P33](OPENCODE_IMPLEMENTATION_HANDOFF.md#p33) |
| [M055](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L959) | open | 009 | Open-shock particle reservoirs, fields, pressure, flux diagnostics and restart phase. | [P33](OPENCODE_IMPLEMENTATION_HANDOFF.md#p33) |
| [M056](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L961) | open | 009 | Distributed/device full-Hall shocks; validate multidimensional shock structure. | [P34](OPENCODE_IMPLEMENTATION_HANDOFF.md#p34) |
| [M057](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L1003) | legacy checked | 010 | `CollisionalHybridStepper`: fixed-step CPU hybrid runs composed with cell-local collisions. | [P35](OPENCODE_IMPLEMENTATION_HANDOFF.md#p35) |
| [M058](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L1008) | legacy checked | 010 | Collisional composition with ideal `EvolvingElectrons`. | [P35](OPENCODE_IMPLEMENTATION_HANDOFF.md#p35) |
| [M059](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L1013) | legacy checked | 010 | Collisional composition with S1 `TransportElectrons` (`eta>=0`, `etaH=de2=0`). | [P35](OPENCODE_IMPLEMENTATION_HANDOFF.md#p35) |
| [M060](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L1017) | legacy checked | 010 | Collisional composition with S2 transport (`eta>=0`, `etaH>=0`, `de2=0`). | [P35](OPENCODE_IMPLEMENTATION_HANDOFF.md#p35) |
| [M061](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L1027) | open | 010 | Persist full RNG state, split phase, source clocks, ID counters and reservoir state. | [P36](OPENCODE_IMPLEMENTATION_HANDOFF.md#p36), [P37](OPENCODE_IMPLEMENTATION_HANDOFF.md#p37) |
| [M062](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L1030) | open | 010 | Explicit rollback for state, counters, RNG and effectful callbacks. | [P36](OPENCODE_IMPLEMENTATION_HANDOFF.md#p36), [P37](OPENCODE_IMPLEMENTATION_HANDOFF.md#p37), [P38](OPENCODE_IMPLEMENTATION_HANDOFF.md#p38) |
| [M063](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L1032) | open | 010 | Accounted Raycon power deposition with defined coupling time and receiving reservoir. [The full feedback span](../benchmark/measurements/raycon_2026_12_27/README.md) passed. Coupled spatial refinement and long-run resource checks remain. | [P38](OPENCODE_IMPLEMENTATION_HANDOFF.md#p38) |
| [M064](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L1034) | open | 010 | MPI cell ownership and device RNG/particle growth for sources; reproducibility contract. | [P39](OPENCODE_IMPLEMENTATION_HANDOFF.md#p39) |
| [M065](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L1056) | open | 011 | Continuous and discrete energy balances for each electron transport term. | [P40](OPENCODE_IMPLEMENTATION_HANDOFF.md#p40), [P41](OPENCODE_IMPLEMENTATION_HANDOFF.md#p41) |
| [M066](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L1058) | open | 011 | Coupled transport stage updates with admissibility checks, rollback and timestep limits. | [P40](OPENCODE_IMPLEMENTATION_HANDOFF.md#p40), [P41](OPENCODE_IMPLEMENTATION_HANDOFF.md#p41) |
| [M067](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L1060) | open | 011 | Transport with collections, MPI/device, checkpoint and time-centered diagnostics. | [P39](OPENCODE_IMPLEMENTATION_HANDOFF.md#p39), [P41](OPENCODE_IMPLEMENTATION_HANDOFF.md#p41), [P43](OPENCODE_IMPLEMENTATION_HANDOFF.md#p43) |
| [M068](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L1135) | legacy checked | 011 | Exact quotient storage and rational projection in the canonical pressure path. | [P35](OPENCODE_IMPLEMENTATION_HANDOFF.md#p35) |
| [M069](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L1139) | legacy checked | 011 | Compose both hyperresistive branches with scalar/collection and collisional consumers. | [P35](OPENCODE_IMPLEMENTATION_HANDOFF.md#p35) |
| [M070](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L1143) | legacy checked | 011 | Independent variation/null/Nyquist, range-rescue, cancellation and retry controls. | [P35](OPENCODE_IMPLEMENTATION_HANDOFF.md#p35) |
| [M071](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L1146) | complete | 011 | Exact-revision numerical/compiler/format checks; measure BigInt/FFT work and memory. | [P01](OPENCODE_IMPLEMENTATION_HANDOFF.md#p01), [P35](OPENCODE_IMPLEMENTATION_HANDOFF.md#p35) |
| [M072](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L1148) | open | 011 | Conditioning qualification and broader transport models and backends. | [P40](OPENCODE_IMPLEMENTATION_HANDOFF.md#p40), [P41](OPENCODE_IMPLEMENTATION_HANDOFF.md#p41) |
| [M073](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L1178) | legacy checked | FINAL | Read source, README, roadmap and design/test owners. | [P00](OPENCODE_IMPLEMENTATION_HANDOFF.md#p00) |
| [M074](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L1179) | legacy checked | FINAL | Separate implemented contracts, partial blocks, missing integration and untested risks. | [P00](OPENCODE_IMPLEMENTATION_HANDOFF.md#p00) |
| [M075](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L1182) | legacy checked | FINAL | Expand CAP-001 to CAP-011 into contracts, slices, gates and measurement strategy. | [P00](OPENCODE_IMPLEMENTATION_HANDOFF.md#p00) |
| [M076](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L1184) | legacy checked | FINAL | Review the complete plan and integrate it with the audit tracker and README. | [P00](OPENCODE_IMPLEMENTATION_HANDOFF.md#p00) |
| [M077](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L1186) | open | FINAL | Execute each slice with exact source, commands, outputs, hardware and CI evidence. | [all](OPENCODE_IMPLEMENTATION_HANDOFF.md#packages) |
| [M078](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L1188) | open | FINAL | Final compatibility matrix; reject unsupported combinations before state mutation. | [P43](OPENCODE_IMPLEMENTATION_HANDOFF.md#p43) |
| [M079](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/5aa628513fb854c96b2b387780edef1ea1faa66b/docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#L1191) | open | FINAL | Independent audit of all public paths and final validation. | [P42](OPENCODE_IMPLEMENTATION_HANDOFF.md#p42), [P43](OPENCODE_IMPLEMENTATION_HANDOFF.md#p43) |
