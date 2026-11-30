# OpenCode package status

Updated 2026-11-09. This is the live operator status for the 44 work packages.
It does not rewrite the frozen `handoff/2026-11-09/WORK_PACKAGES.json`; that
packet remains the historical handoff. `open` still means at least one
applicable G1–G10 gate is missing.

Status values: `open`, `in progress`, `source reviewed`, `runtime accepted`,
`science accepted`, `resource accepted`, `complete`, `blocked`.

| Package | Status | Current evidence / next gate |
|---|---|---|
| P00 Freeze and reconcile | complete | 40/40 frozen packet artifacts hash-match; primary head `563888f` and all 7 protected files hash-match; baseline `5aa6285` is an ancestor of the isolated checkout and its `src/ext/test/Project.toml/.github/workflows` tree hash `39b83f…` matches `CODE_TREE_BASELINE.txt`; support matrix F01–F34 plus cross-cutting variants is present. Host: Apple M5, macOS 26.5.1, Julia 1.12.7/1.13.1 local; exact-head CI uses 1.12.7/1.13.3. OpenCode is the named integration owner and sole active writer; lane boundaries are in `PLAN.md`. |
| P01 Close CI/compiler regressions | complete | Exact-head [run 42818184257](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/42818184257) at `3d35fa3` passes **29/29 jobs**: all 11 groups on Julia 1.12.7 and 1.13.3, formatting, 2-/4-/8-rank MPI and both CUDA host loads. Group 11 records **86** (1.12.7) / **77** (1.13.3) whole-package JET reports with package-located **0** against the unchanged cap 86; the `main` baseline was re-measured at 86/79 ([run 42765960739](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/42765960739)). Full groups include Aqua and the concrete JET calls. Later commits are documentation only; the source tree matches `3d35fa3`. |
| P02 Serial collision resources | science accepted | `test_collisions.jl` passes on Julia 1.13.1/SpectralOperators 0.1.9, covering BGK/Coulomb/MCC/ionization conservation, unequal weights, odd-N, extreme scales, determinism, transactional failure and alias checks; `test_collisional_physics.jl` passes 896+60 invariants. The registered suites are in the green 29/29 exact-head run 42832925198. M013 complete-call timing/allocation/peak-memory and extreme-occupancy production targets remain open. |
| P03 Rank/device collisions | open | Depends P02/P08/P13; no real-rank/device acceptance. |
| P04 Bounded Yee families | science accepted | Current bounded scope has independent tests: `test_bounded_maxwell.jl` covers analytic periodic dispersion, PEC/mixed cavity modes, spatial/temporal second order, pulse transport/reflection, divergence and energy/Poynting (local Julia 1.13.1, SpectralOperators 0.1.9: all testsets pass). `test_yee_longitudinal_pic.jl`, `test_yee_electromagnetic_pic.jl`, `test_yee_impact_longitudinal_pic.jl` and `test_yee_absorbing_longitudinal_pic.jl` cover independent two-kick continuity/work, both polarizations, force-driven refinement, late-failure undo and checkpoint/archive continuation; they are in the green 29/29 exact-head run 42832925198 at `8644e7f`. G9 is still open but materially improved: the exact-rational deposition now reuses cumulative primitives across adjacent edges/nodes and fuses the shared field-gather weights, reducing a warmed local 8-cell/2-particle step from 1,944,576 to 763,184 bytes (61%) with all exact longitudinal/EM/impact/capture tests unchanged. The remaining ~0.76 MB is still not resource-accepted. A fresh final audit also remains; P05–P07 keep the general material/absorber/production scope open. |
| P05 General material boundaries | open | D2/3 crossed-cell/face/edge/corner and repeated events still missing. |
| P06 Absorbers/open coupling | open | PML/conductive source exists; reflection spectra, corners and coupled plasma exits pending. |
| P07 Nonperiodic production composition | open | Depends P05/P06/P10/P14/P31. |
| P08 Distributed layout | in progress | Local 8-rank MPI metadata/alias run passes all 8 ranks: 80/80 span checks each and 11,016/11,016 collective rejection checks in ~4.5 min; this exercises the real 4x2 decomposition and every origin rank. Primitive operators/2/4/8-rank CI are green, but broader layout/conditioning, unequal/empty partitions and changed-rank restart remain open. |
| P09 Pencil solver lifecycles | open | Some 2-rank model controls; production families/restart pending. |
| P10 Broader distributed families | open | Depends P09/P35. |
| P11 Repartition and scaling | open | Changed layout/rank and multi-node scaling pending. |
| P12 GPU primitive contracts | in progress | Metal primitives pass on the actual Apple M5 with pinned SpectralOperators 0.1.9 and private storage: 3,202/3,202 storage, 84 gathered-admission, 220 field-rejection, 44 empty-population, 166 scheduling, 42 barrier/commit, 522 uniform-push, 108 free-drift/electric, 96 magnetic-rotation, 86 parameter-rejection, 78 original-factor, 12 unresolved-timestep and 516 shape-boundary checks. CUDA actual-NVIDIA kernels/range/failure, fixed-cost timing and any resident Metal lifecycle remain open. |
| P13 Resident first solvers | open | CUDA source + host controls; actual device lifecycle and Metal resident solver pending. |
| P14 Resident physics families | open | Depends P13/P35. |
| P15 Multi-GPU | open | Not implemented. |
| P16 Implicit audit/common owner | open | Source + focused; redundant FFT/Krylov optimization and true-residual acceptance pending. |
| P17 Coupled implicit hybrid | in progress | Local Julia 1.13.1/0.1.9 passes the independent exact-rational Picard oracle (48), failure rollback (26) and bitwise checkpoint/archive continuation (6). The evolving-pressure four-node/row, dependency-direction and schema2 tests exist but were not rerun in this pass. Temporal order/refinement, EM/geometry and measured resource gates remain open. |
| P18 Coupled implicit EM | open | Source + focused; D2/3/boundary/relativity/backend and science pending. |
| P19 Shear/toroidal annulus | in progress | Local Julia 1.13.1/0.1.9 passes coupled toroidal-annulus essentials (98) and periodic-shear essentials (52), covering actual particle/field evolution and restart. Weighted adjoint, physical boundary work, equilibria and resource gates remain open. |
| P20 Full curvilinear/toroidal | open | Axis/material/equilibria/imports/backends missing. |
| P21 Slab gyrokinetics | in progress | Local Julia 1.13.1/0.1.9 passes full-f essentials (42) and independent oracles: Ring-TSC deposit/Larmor radius (10), full-k field solve with E×B/parallel drift and free-energy diagnostics (1174), invariant/domain guards (14). Collective mode/truncation order/refinement, solve-failure/reuse and resource gates remain open. |
| P22 Broader gyrokinetics | open | Geometry/collision/kinetic-EM/backends missing. |
| P23 Adaptive ES boundaries | in progress | Constructor defect fixed in `93acac8`; adaptive and periodic-adaptive focused suites passed both Julia runtimes (runs 42602594357/42602603461) and rerun locally on Julia 1.13.1/0.1.9 at 325+384 assertions. Material/electrode/mixed-axis, independent refinement and resource gates remain open. |
| P24 Adaptive hybrid/EM/subcycling | open | Hybrid/EM AMR, subcycling and device hierarchy not implemented. |
| P25 Pinned references/wave matrix | in progress | Quick validation cases 21 (published Preisser summary), 22 (spacecraft diagnostics) and 23 (multidimensional shock ramps) pass locally with exact constructed references; the case 21 comparator rejects perturbed/geometry controls. Production oblique/kinetic/thermal/EM matrix, external NHDS/Hybrid-VPIC cases 27/28 and uncertainty remain open. |
| P26 Nonlinear profiles/datasets | open | Matched datasets/builds and full profiles pending. |
| P27 Cross-family validation | in progress | The quick matrix passes all 20 selected cases with the test extras installed: analytic Poisson/Hall/spectral/particle-push/coupling/boundary/closure/metrics/IO/API/runtime/threaded/parallel/MPI/HDF5/distributed-FFT plus published Preisser summary, spacecraft diagnostics and multidimensional ramps. Case 16 HDF5 roundtrip and case 17 forward/roundtrip FFT pass with the optional extensions. Deeper cases 18–20 and 24–35 remain unrun. |
| P28 Error-matched effectiveness | open | No frozen comparative campaign. |
| P29 Arbitrary species/schedules/IO | science accepted | Local Julia 1.13.1/0.1.9 passes `test_empic_persistent_schedule.jl` 306+24+4+10+32+34 (calendar/force reference, caps/empty rows/tiny gaps, adaptive decisions, transactional retry, final midpoint current, schema3 raw/archive/corruption), `test_empic_species.jl` 634 (fixed populations, summed midpoint current, all-species combination, fast-step, late rejection, state-preserving preflight, checkpoint/archive/strided restore) and `test_empic1d_species.jl` 380 (specialized currents/continuity/phases, planar/late rejection, restart, dividing schedules, unequal-mass refinement order ~1.95, S1 migration). Exact-head full CI remains; broader collision/boundary/partition/device intersections stay open. |
| P30 Coupled controller | in progress | Nine-path source adopted in `dd2c268`; schema-4 tag hardening `93acac8`; focused essential passed both Julia runtimes at `0bf27af` (3556/3556 latest, run 42612416738). Local Julia 1.13.1/0.1.9 also passes the independent projected Euler–Heun reference (800), cuts/seam/pending force (432), rejection/late rollback/schema4 restart (100), relativistic C1 (88), exact right edge (28) and view destinations (46). NGP jump, true-error/effectivity, replay portability and resource gates remain open. |
| P31 Schedule/source/boundary/backend intersections | open | Depends P30/P35/P05/P09/P14. |
| P32 Full-Hall open shock | open | Source + focused; physical boundary regime and sweeps pending. |
| P33 Open pressure/transport/inertia | open | Depends P32/P40/P41. |
| P34 Open shocks distributed/device | open | Depends P33/P10/P14. |
| P35 Composed sources/thermal/CGL | in progress | The reported CGL direct-restore/continuation mismatch was a test-fixture closure alias, not a production defect: the inner `make()` assigned the enclosing `st`/`ps`, so `reference === st` and every restore compared the source to itself. `test_collisional_cgl.jl` now uses independent local names, asserts object independence, and exercises direct `_restore_checkpoint_state!` continuation; local Julia 1.13.1/SpectralOperators 0.1.9 passes 17/17, and the exact-head focused `collisional-cgl` run [46446955997](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/46446955997) passes on Julia 1.12.7 and latest stable. Native energy/entropy, whole-step resource and broader composition gates remain open. |
| P36 Reaction growth/namespaces | open | Primitives exist; complete reaction/neutral/growth composition pending. |
| P37 Variable/higher-order source | open | Post-field stochastic split remains first order; order/retry/restart pending. |
| P38 Accounted RF/ray/radiation | open | Standalone components; accounted reservoir/coupling/restart pending. |
| P39 Rank/device sources/RNG growth | open | Depends P03/P10/P14/P36–P38. |
| P40 Limited/state-dependent/anisotropic conduction | open | Frozen proposal unapproved; design/domain decisions and implementation absent. |
| P41 Full drag/inertia/tensors | open | Reduced exchange/algebraic CGL/transverse filter are not these models. |
| P42 Whole-code audit/optimization | open | Depends all packages. |
| P43 Compatibility/docs/release | open | Depends P42. |

## Confirmed defect ledger for current work

| Candidate | Dimension | Verification | Status | Fix | Reverify |
|---|---|---|---|---|---|
| `empic_collection.jl` bare-symbol ternaries | parser/correctness | Retained raw log lines 765–771 and MPI artifact | fixed | explicit `: :planar` in both sites (`d95ba9c`) | exact-head package load pending |
| Implicit-hybrid report policy field access | compiler/JET | `5703c95` job 128983114996 full chains | fixed | typed solver local and arity-specific metric dispatch (`d95ba9c`) | exact-head JET pending |
| `_CartesianAMRPatch` `valid` mask type | correctness/runtime | `57980ae` jobs 128999430606/909: four `MethodError` at hierarchy construction | fixed | `map(!, covered)` (`93acac8`) | adaptive focused suites queued |
| Coupled checkpoint tag acceptance by key presence | persistence/robustness | Source audit: `integrator`/`particle_layout`/`polarization` values were not checked | fixed | explicit tag/value admission (`93acac8`) | coupled schema-4 test pending |
| CGL direct-restore continuation mismatch | test integrity | Identity probe showed `reference === st` and `reference.inner === st.inner`; the fixture reset the source clock before capture, so the reference saved `(0.0,0)` and stepped to `(0.001,1)` while the target reached `(0.002,2)` | fixed | distinct `state`/`particles` locals in `test_collisional_cgl.jl`; restored direct-restore continuation and added identity assertions | focused remote passed 46446955997 |
| Metal scalar-indexing residency assumption | test/backend setup | Actual M5 run: `test_gpu_backend.jl:227` expected scalar indexing on a device array to throw, but Metal's default unified memory allows it (3,201 pass / 1 fail) | fixed | `test/run_metal_backend.jl` writes `[Metal] default_storage = "private"` and pins registered SpectralOperators 0.1.9 before instantiation | actual-M5 pinned rerun passed all 5,176 Metal checks |
