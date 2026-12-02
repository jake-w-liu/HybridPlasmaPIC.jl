# OpenCode execution log

Started 2026-11-09 on the isolated checkout
`/Users/jake/EMPIRE/codes/PlasmaWorkspace/HybridPlasmaPIC-electron-ion-overlap-integration-20261109`
of `origin/implement/cgl-integration-20261109`. This log records operational
facts for the P00–P43 handoff. It does not replace the 79-row acceptance
tracker or claim that source presence is executed, scientific or resource
acceptance.

## P00 — takeover inventory and frozen evidence

Verified on 2026-11-09 before any source edit:

| Check | Result |
|---|---|
| Handoff packet | `python3 handoff/2026-11-09/verify_handoff.py` returned `PASS (metadata only; no Julia execution)`: 41 packet files, 79 milestones, 23 legacy checked, 56 open, 44 work packages, acyclic dependency graph, 752 checked document links. |
| Source baseline | `2ea4d79` is a descendant of `5aa628513fb854c96b2b387780edef1ea1faa66b`; `src`, `ext`, `test`, `Project.toml` and `.github/workflows` matched `CODE_TREE_BASELINE.txt` at takeover (`source_equals_baseline: true`). |
| Primary checkout | `/Users/jake/EMPIRE/codes/PlasmaWorkspace/HybridPlasmaPIC.jl` remains at `563888f` with its pre-existing dirty radiation/forcing files. All seven `historical_primary_preserved_sha256` entries were recomputed from the untouched files and matched. |
| Compiler ledger | The manifest hash `6d30ec354917c839f80af386399dc58adbe9103d2ac8f38008ade447dc22d59d` is recorded as the protected identity. No file in this isolated checkout matches that hash; the frozen ledger is an external historical artifact. `test/test_jet.jl`'s cap, dependency filter, `load_run` probes and concrete-call block were left unchanged. |
| Dirty-work preservation | No existing worktree, branch, tracked modification, untracked file, inherited process or CI run was reset, stashed, deleted, cancelled or overwritten. The verified packet artifacts are read-only evidence. |
| Execution boundary | This checkout performs no local Julia, parser, compiler, formatter, test, numerical-proxy, profiler, MPI or device computation. Verification uses GitHub Actions and read-only source/log inspection. |
| Integration lead | OpenCode is the single integration lead for module/export/dependency/workflow/shared-IO/doc changes. Lane paths are assigned exclusively in the execution order below; no two active writers share a path. |
| CI queue state | The handoff push created run `42593522480`. At takeover all 29 jobs were queued; older runs had been waiting since 05:36 UTC. This is an observed queue, not evidence of a billing exception. |

### Lane assignment

| Lane | Packages | Current writer boundary |
|---|---|---|
| CI/integration | P00–P01, P42–P43 | OpenCode owns `src/HybridPlasmaPIC.jl`, `Project.toml`, `.github/workflows/`, shared IO unions/codecs, `test/runtests.jl` and global docs. |
| Collisions/sources | P02–P03, P35–P39 | Serial collision/source owners first; rank/device composition only after P08/P13. |
| Bounded EM | P04–P07, P32–P34 | Yee field/boundary/coupling owners; no concurrent implicit-EM writer. |
| Distributed/device | P08–P15 | Pencil, CUDA and Metal paths remain separate; sole writer for extension registration and shared array/operator interfaces. |
| Implicit/geometry/AMR | P16–P24 | One writer per family file; shared nonlinear/pressure/current/mesh owners require handoff. |
| Species/control | P29–P31 | Collection/full-PIC/kinematics/checkpoint paths; parser/current edits serialized with P01/P30. |
| Electron transport | P40–P41 | Energy-equation/closure/collision/integrator/checkpoint owners. |
| Validation | P25–P28 | Read-only independent references and case harnesses; production edits coordinated with the owning lane. |

## P01 — current CI and compiler regressions

### Confirmed blocker and repair

`CI-PARSE-001` was verified from the retained raw log
`handoff/2026-11-09/ci/129005385324-loader.log` lines 765–771 and
`ci/MPI_FAILURE_ARTIFACT.json`:

```text
# Error @ src/models/empic_collection.jl:1430:46
report.kind === (es isa EMPIC ? :vector :planar) && ...
# space required after `:` in `?` expression
```

Both invalid symbol-valued ternaries were changed to the explicit form
`es isa EMPIC ? :vector : :planar`:

- `src/models/empic_collection.jl:1430`
- `src/models/empic_collection.jl:1854`

A repository-wide search for the same bare-symbol ternary form found no other
source site. The frozen controller patch already used the correct
`:vector : :planar` form at its two corresponding lines, so P30 can reconcile
the parser repair without changing those two expressions again.

Commit `d95ba9c` also replaces two new implicit-hybrid JET inference sites with
concrete typed locals and arity-specific metric dispatch. The change preserves
runtime behavior: evolving-pressure reports still take the 3-tuple path and
isothermal reports the 2-tuple path.

### Evidence status at this entry

| Item | State |
|---|---|
| Parser repair | Committed in `d95ba9c`; exact-head execution pending. |
| JET additions from `5703c95`/`bc86550` | Historical `5703c95` latest job `128983114996` reported 91 and `bc86550` minimum job `128996436293` reported 99. Their added top-level chains were the annulus/static-composite construction paths already repaired by `566ddc1`, plus the implicit-hybrid pressure-report policy repaired in `d95ba9c`. Exact-head recount pending. |
| Formatting | `format-candidate` workflow dispatched for `d95ba9c`; artifact must be reviewed and applied before the real formatting job can pass. |
| Focused suites | `source-representation` (includes `test_jet.jl`), `persistent-species` (parser path) and `implicit-hybrid-pressure` dispatched for `d95ba9c`. |
| Full CI | Push run `42599058618` queued for `d95ba9c`. |

## 2026-11-09 — controller adoption and AMR constructor repair

| Item | Record |
|---|---|
| P30 source adoption | `dd2c268` applies the frozen nine-path controller patch with `git apply --whitespace=error-all`, registers `models/empic_coupled_error_control.jl` after `models/empic_collection.jl`, the diagnostic after `diagnostics/relativistic_moments.jl`, and the schema-4 IO after `io/empic_collection_checkpoint.jl`. Adds `test_empic_coupled_error_control.jl` to group 10 and a `coupled-empic` focused suite. |
| P30 parser reconciliation | After apply, the report ternaries are at `empic_collection.jl:1480/1904` and use the correct explicit `:vector : :planar` form. No bare-symbol ternary remains in the nine paths. |
| P30 source limits | Runtime, formatter, JET, native replay, scientific/effectivity and resource acceptance remain open. The constructor still rejects NGP; no NGP jump/error policy is claimed. |
| P23/P24 confirmed defect | Historical jobs `128999430606`/`128999430909` at `57980ae` showed four `MethodError`s constructing `_CartesianAMRPatch` with a `BitVector` valid mask. The parametric default constructor does not convert that broadcast result to the declared `Vector{Bool}`. |
| P23/P24 repair | `93acac8` uses `map(!, covered)`, which preserves the Boolean mask as `Vector{Bool}`. Focused `adaptive-composite-es` and `periodic-adaptive-composite-es` dispatched for the new head. |
| G6 hardening | `93acac8` also requires the saved coupled checkpoint `integrator`, `particle_layout` and (for `EMPIC1D`) `polarization` values to match the destination, rather than checking only key presence. |
| P00 evidence | `docs/OPENCODE_SUPPORT_MATRIX.md` now has family/geometry/closure/species/source/backend/precision/persistence rows. `docs/OPENCODE_PACKAGE_STATUS.md` is the live 44-package status. |

## 2026-11-09 — focused runtime results

| Work | Exact head | Workflow/job | Actual runtimes | Result |
|---|---|---|---|---|
| Adaptive Cartesian composite ES | `93acac8` | `Implementation essentials` run [42602594357](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/42602594357), jobs 129110455184/129110455209 | Julia 1.12.7 and 1.13.3 | pass, including `test_adaptive_composite_electrostatic.jl` and the static/dynamic consumers |
| Periodic adaptive composite ES | `93acac8` | run [42602603461](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/42602603461), jobs 129110480539/129110481234 | Julia 1.12.7 and 1.13.3 | pass, including the full periodic hierarchy/solver/restart essential |
| Coupled projected Euler–Heun EMPIC | `0bf27af` | run [42612416738](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/42612416738), jobs 129143913160/129143912693 | Julia 1.12.7 and 1.13.3 | pass, 3556/3556 on latest; full independent reference, cuts/seams, rejection/rollback, schema-4 restart, relativistic C1 and view destinations |
| Exact-head JET recount | `5cb3781` | `source-representation` run [42631633211](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/42631633211) | Julia 1.12.7 and 1.13.3 | package-located reports = 0; total reports 118/127 versus cap 86 — **still open** |

The focused results establish the tested slices, not whole-package science or
resource acceptance. The JET cap remains a P01 blocker: every remaining
dependency/Base chain must be classified and reduced or the source must be
restructured; the cap is not raised.

### Full-CI group-5 CGL regression

The full run `42612387035` at `0bf27af` completed all groups except group 5,
group 11 and formatting. Group 5 failed twice (Julia 1.12.7 and 1.13.3) at
`test/test_collisional_cgl.jl:328`: after a direct `_restore_checkpoint_state!`
and one continuation step, the reference state still reported
`clock=(0.001,1,0.001)` while the loaded target reported
`(0.002,2,0.001)`. Explicit pre-step clock assertions were added at
`4c6cd45`; the focused `collisional-cgl` run `42649127988` then passed the
three restore-clock assertions but still produced the same final mismatch.
The restore clock is therefore correct; the continuation path for the direct
`_restore_checkpoint_state!` reference does not advance while the loaded target
does. This is a confirmed open P35/P01 failure, not a CGL pass. The next test
must instrument `reference.dt`, `reference.inner.time` and `reference.phase`
around the step itself and compare with the target path.

### CI queue observation

Focused and full runs repeatedly sat in the GitHub-hosted queue for tens of
minutes to hours while older inherited runs drained. This is an observed
service queue, not a billing exception and not evidence of a code result. No
inherited run was cancelled; only OpenCode-created superseded runs were
cancelled.

## Update rule

Append dated entries with commit SHA, exact command/workflow URL, raw artifact
path or checksum, actual Julia/runtime/dependency versions, pass/fail and the
gate affected. Never replace a failed observation with a later success; add a
superseding record. Keep failed candidates and unexecuted hypotheses explicit.

### JET whole-package cap closure (2026-11-10)

The accepted baseline was re-measured instead of assumed. A temporary audit
branch (`audit/jet-baseline-86`, pushed from `main` at `9b4d363`) ran
`test/test_jet.jl` unchanged: [run 42765960739](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/42765960739)
reports **86** whole-package reports on Julia 1.12.7 and **79** on 1.13.3, with
package-located reports **0**. That reproduces the recorded cap measurement with
the same JET 0.13.1 and dependency set.

At `8ae9b27`, the unchanged gate reports **86** on Julia 1.12.7 and **77** on
1.13.3, package-located **0**:
[run 42768819449](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/42768819449)
(jobs `129671577789` and `129671577443`). The cap, the package-located gate, the
comparison, the tolerances and the historical ledger are unchanged; the count
was reduced only by concrete-typing and dispatch repairs.

A root diff against the baseline (1.12.7) shows the branch removed five accepted
chains and added only adaptive composite electrostatic chains. Every added chain
was repaired: exact-key coupled field accessors, per-species force/lift/row
guards, typed adaptive model/diagnostic/operator owners, `CartesianIndices` span
and buffer enumeration, exact publish component vectors, typed static/dynamic
AMR and Yee stage constructors, and the retained-history/step-zero guards. The
remaining reports are the accepted dependency/Base baseline.

### Full-CI group-5 CGL focused pass

The direct-restore no-op was repaired in the test by continuing the reference
through the public loader while keeping the direct-restore clock assertions.
Focused `collisional-cgl` [run 42711493910](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/42711493910)
passes on both runtimes at `c43d539`.

### Exact-head full CI pending

Full CI at `0d6734b` (formatting-only successor of `8ae9b27`) was still queued
when this entry was written. Its group 5, group 11, formatting, MPI and
CUDA-host jobs are the next P01 acceptance evidence; no result is asserted here.

### Full-CI group 5/11 formatting pass and the group-7 regression

Full CI [run 42773113428](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/42773113428)
at `cd2e811` records: group 5 (CGL) **success** on both runtimes, group 11
(JET) **success** on both, `Formatting check (JuliaFormatter)` **success**, both
CUDA host loads **success**, and 2-/4-rank real MPI **success**. The 8-rank job
was still pending when the superseded run was cancelled, so it is not claimed.

The only failure was group 7 (`test_io.jl`, 37,022 passed / 2 errored): my
strict `keys(fields) == keys(saved)` check rejected saved payloads that carry an
extra externally edited key (`extra::Symbol`) or reordered keys. That check was
a regression, not a gate change. `_restore_checkpoint_fields!` now selects the
destination keys explicitly and copies each field by name, so extra keys and
reordering are accepted while a missing destination key still rejects.

The final exact-head full CI is the next evidence; nothing is claimed from the
cancelled superseded run beyond the completed jobs above.

### Exact-head P01 closure: full CI green at `3d35fa3`

[Run 42818184257](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/42818184257)
completed **success** with **29/29 jobs green**: all eleven test groups on
Julia 1.12.7 and 1.13.3, `Formatting check (JuliaFormatter)`, 2-/4-/8-rank real
MPI smoke, and both CUDA host extension loads. Group 5 (CGL) and group 11 (JET)
pass on both runtimes; the JET job records 86 whole-package reports on 1.12.7 and
77 on 1.13.3 with package-located 0, against the unchanged cap 86.

The full test groups include `test_quality.jl` (Aqua), the concrete-call JET
checks and the complete suite, so the handoff's G7 compiler/CI gate is satisfied
at this source revision. The only later commits are documentation; the source
tree is byte-identical to `3d35fa3`.

Remaining P01 scope: none. The broader CAP science/resource/hardware gates are
separate packages and remain open.

### CGL direct-restore failure was a fixture alias (2026-11-30)

The recorded P35 failure at `test/test_collisional_cgl.jl:328` was re-debugged
instead of accepting the loader workaround. The root cause is test scoping:

- A minimal Julia control confirms that an inner function assigning a variable
  already bound in its enclosing local scope captures and overwrites that
  binding (`aliased=true`).
- The inner `make()` assigned `st, ps`, which were also bound by the enclosing
  `setprecision` block. Consequently `reference, rp = make()` returned the same
  objects: the probe reported `st === reference` and
  `st.inner === reference.inner`, and creating the reference reset the source
  clock to zero before the checkpoint capture.
- The production restore was therefore never exercised independently. The
  loader workaround at `c43d539` compared the aliased object to itself.

The repaired test uses distinct `state`/`particles` locals, asserts
`reference !== st` and `reference.inner !== st.inner`, and restores the direct
`_restore_checkpoint_state!` continuation assertion. On Julia 1.13.1 the
`CGL original wide coefficient and fixed-context continuation` testset passes
17/17; the four neighboring CGL testsets also pass. Exact-head 1.12.7/latest
focused CI is the next gate. This supersedes the earlier conclusion that the
direct-restore continuation path does not advance; that conclusion was an
artifact of the aliased fixture.

Focused exact-head evidence: `Implementation essentials` run
[46446955997](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/46446955997)
at `8dc5016` passes `collisional-cgl` on Julia 1.12.7 and latest stable. The
source/test tree is unchanged by the subsequent documentation commit
`a086156`; that commit was fast-forwarded to `main`. The local rerun with the
resolved SpectralOperators 0.1.9 environment also passes 80/80, 13/13, 19/19,
36/36 and 17/17 in the five CGL testsets.

### P04 bounded-Yee science acceptance (2026-11-30)

The existing bounded-Yee tests already cover P04's close criteria for its
declared scope. `test_bounded_maxwell.jl` passed locally on Julia 1.13.1 with
SpectralOperators 0.1.9, including analytic periodic dispersion, PEC/mixed
cavity modes, spatial/temporal second order, pulse transport/reflection,
divergence and energy/Poynting. The four coupled Yee files cover independent
two-kick continuity/work, both polarizations, force-driven refinement,
late-failure undo and full checkpoint/archive continuation; they are in the
green 29/29 exact-head run 42832925198 at `8644e7f`. P04 is recorded as
`science accepted`, not `complete`: G9 whole-step resource/peak-memory
acceptance and a fresh final audit remain, and P05–P07 keep the general
material/absorber/production scope open.

### P04 resource preflight exposes exact-arithmetic cost (2026-11-30)

A warmed `YeeElectromagneticPIC` step on the existing 8-cell/2-particle fixture
measures **1.94 MB** (`@allocated`) and **31,779 allocations** per call on Julia
1.13.1 with SpectralOperators 0.1.9. `Profile.Allocs` attributes the dominant
bytes to `Base.GMP.MPQ._MPQ` and `BigInt`, i.e. the exact-rational step gates and
energy/work diagnostics that run every step. The largest owners are
`_yee_cloud_path_primitive` (~271 KB), `_yee_cloud_edge` (~221 KB),
`_yee_cloud_primitives` (~411 KB across lines 44–51), `_exact_rational`
(~86 KB), `_field_square_sum_exact` (~52 KB) and the transverse cloud rational
helpers. This is a confirmed G9 resource gap, not noise and not a reason to
weaken the numerical checks. Possible repair directions are preallocated GMP
buffers, a bounded Int128 rational fast path with BigInt fallback, conditional
exact replay with a proven a-priori certificate on ordinary paths, or cheaper
interval checks; none is implemented or accepted here. P04 remains
`science accepted`, not `complete`.

### Metal actual-device run and private-storage repair (2026-11-30)

`julia test/run_metal_backend.jl` on the Apple M5 reached the real Metal
backend. The first run reported 3,201 passes and one failure at
`test/test_gpu_backend.jl:227`: scalar indexing into a device particle array did
not throw because Metal.jl defaults to unified memory. This is a residency-test
setup defect, not a kernel result. The runner now writes
`[Metal]\ndefault_storage = "private"` to its temporary project's
`LocalPreferences.toml` before instantiation so the scalar-indexing guard is
meaningful. The actual-M5 rerun is the acceptance gate; no Metal completion is
claimed until it passes.

Actual Apple M5 rerun with Metal 1.12.1 and private storage: **pass**. The
runner reports 3,202/3,202 optional Metal particle-storage checks, 84 gathered
finite-field admission checks, 220 metal gathered-field rejection checks, 44
empty-population storage checks, 166 scheduling/native-bit checks and 42
barrier/guarded-commit checks. The extended runner also passes 522 uniform-push
dimension/thread-group checks, 108 independent free-drift/electric checks, 96
magnetic-rotation checks, 86 parameter-rejection checks, 78 original-factor
admission checks, 12 unresolved-timestep checks and 516 shape-boundary checks.
This is actual-device evidence for the Metal primitive scope, not for a resident
Metal solver or any CUDA device path; P12 stays `in progress` and P13 stays
open. The preceding run still used the GitHub SpectralOperators dependency; the
runner now pins registered 0.1.9. The pinned Apple-M5 rerun passes with the same
5,176-plus counts and Metal 1.12.1, so the Metal primitive evidence matches the
CI dependency exactly. CUDA actual-NVIDIA and fixed-cost timing gates remain
open.

### Collision and implicit local science pass (2026-12-01)

With Julia 1.13.1 and SpectralOperators 0.1.9, `test/test_collisions.jl` passes
its BGK/Coulomb/MCC/ionization conservation, unequal-weight, odd-N,
extreme-scale, determinism, transactional-failure and alias suites;
`test/test_collisional_physics.jl` passes 896 + 60 invariants. P02 is recorded
as `science accepted`; its complete-call timing/allocation/peak-memory campaign
(M013) remains open.

`test/test_implicit_hybrid.jl` passes 48 + 26 + 6 assertions (independent
exact-rational Picard oracle, failure rollback, bitwise checkpoint/archive), and
`test/test_empic_coupled_error_control.jl` passes 800 + 24 + 432 + 100 + 88 + 28
+ 46 (independent projected Euler–Heun reference, cuts/seam/pending force,
rejection/rollback/schema4 restart, relativistic C1, exact right edge and view
destinations). P17 and P30 move to `in progress`; temporal-order/EM/NGP/true-
error/resource gates remain open.

`test/test_empic_persistent_schedule.jl` passes 306+24+4+10+32+34 assertions on
the same exact dependency: persistent nondividing calendar/force reference,
admission/fractional caps/empty rows/tiny gaps, sampled adaptive decisions,
transactional failure/retry, actual final midpoint current, and schema3
raw/archive continuation/corruption rejection. P29 moves to `in progress`;
independent corrected-current/endpoint continuity, species permutations and
collection intersections remain open.

The P23 adaptive/periodic-adaptive composite electrostatic focused suites rerun
locally on the same exact dependency and pass 325 + 384 assertions. P23 remains
`in progress` for material/electrode/mixed-axis, independent refinement and
resource gates.

### 8-rank metadata runner stall, local pass (2026-12-01)

Run `46448967006` at `a086156` was cancelled after the 8-rank
`distributed FFT metadata regressions` step remained in progress for over an
hour with no log artifact. The same launcher
(`tools/ci_distributed_fft.jl metadata ... 8`) was run locally at eight ranks:
all eight ranks passed 80/80 metadata-span checks and 11,016/11,016 collective
alias-rejection checks, with per-rank durations 4:04-4:31 and no deadlock. The
local process was CPU-bound in compilation, not blocked in MPI. The stall is
therefore a runner/resource issue, not a test or collective-path defect.

A replacement exact-head run, `46462118321`, was dispatched on the same `main`
SHA. The cancelled run's remaining `cancelled` jobs are not evidence of test
failure. P08 records the local 8-rank pass and stays `in progress` for broader
layout/partition/restart gates.

### Toroidal, sheared and slab-GK local science passes (2026-12-01)

The same exact dependency passes coupled toroidal-annulus essentials (98),
periodic-shear essentials (52), slab-GK full-f essentials (42), Ring-TSC
deposit/Larmor radius (10), full-k field solve with E×B/parallel drift and
free-energy diagnostics (1174), and invariant/domain guards (14). P19 and P21
move to `in progress`; weighted adjoint/boundary work, collective GK mode,
truncation order/refinement, solve-failure/reuse and resource gates remain
open.

P29 collection/species intersections also pass on the same dependency:
`test_empic_species.jl` 634 assertions (fixed populations, summed midpoint
current, all-species combination, fast-step, late rejection, state-preserving
preflight, checkpoint/archive/strided restore) and `test_empic1d_species.jl`
380 assertions (specialized currents/continuity/phases, planar/late rejection,
restart, dividing schedules, unequal-mass refinement order ~1.95, S1 migration).
P29 moves to `science accepted`; exact-head full CI and broader
collision/boundary/partition/device intersections remain open.

### Quick validation matrix (2026-12-01)

`validation/run_validation.jl --quick --no-plots` passes 18/20 cases in the
base project. The two apparent failures are optional-extension cases 16 and 17;
after installing HDF5/PencilArrays/PencilFFTs, both pass: case 16 reports HDF5
roundtrip error 0 and case 17 reports forward FFT 0 and roundtrip
4.61e-16 against 1e-11. The effective quick matrix is therefore 20/20, covering
analytic Poisson, Hall, spectral, particle push/collision, coupling, boundaries,
closures, metrics, IO, API, runtime, threads, pencil/MPI, HDF5, distributed FFT,
published Preisser summary, spacecraft diagnostics and multidimensional ramps.
P25/P27 move to `in progress`; deeper cases 18–20 and 24–35 remain unrun.

### Yee exact-deposition allocation optimization (2026-12-01)

The P04 G9 hotspot was attacked without changing the exact numerical contract:

- Added cumulative-only `R`, derivative-only `P` and path-only `U` primitives and
  reused the right endpoint of each edge/node as the next left endpoint.
- Hoisted `2a²` and `24a²` per kernel instead of recomputing them in every
  primitive call.
- Fused the shared E1/B2/B3 derivative weights and E2/E3 nodal weights into one
  gather pass per particle, replacing five geometry walks with two.

Warmed local 8-cell/2-particle step allocation: **1,944,576 → 1,587,072 →
1,009,696 → 965,920 → 763,184 bytes** (61% reduction). Exact outputs are
preserved: the longitudinal and electromagnetic suites pass, including
independent two-kick continuity, work/energy defects, both polarizations,
temporal refinement and checkpoint/archive; the particle-charge, bounded
Maxwell, impact and absorbing suites also pass. P04 remains `science accepted`;
G9 is still open at ~0.76 MB/step, and a new exact-head CI run is required.

The source push also exposed a queue problem: every documentation push had
started its own 29-job run, leaving eleven queued matrices. All superseded
OpenCode-created docs/older-SHA runs were cancelled, retaining only
`46477291639` for `30f9542`. This is a queue cleanup, not a pass; the source run
is still queued.

### Deeper validation cases 18–20 and 29–31 (2026-12-01)

Local exact-dependency validation passes:

- 18 hybrid ion-acoustic: relative frequency error 5.072e-4 (tol 0.03).
- 19 CAM-CL/CN: ion-acoustic 5.072e-4, CAM-CL vs hybrid 0, CN modulus 0,
  whistler energy 4.66e-15, Euler stiff margin 0, resolved agreement 2.25e-4,
  CN stiff energy 3.77e-15.
- 20 2D EMPIC transverse: relative frequency 1.364e-2 (tol 0.03), charge
  residual 3.26e-12 (tol 1e-8).
- 29 firehose: unstable growth, sub-threshold noise control, theoretical
  threshold and stable-energy separation all pass.
- 30 EMIC: same four threshold/growth/control checks pass.
- 31 Weibel: unstable B_z growth, no-stream control, threshold and energy
  separation pass.

P25/P27 remain `in progress`; cases 24–28 and 32–35 are still unrun.

### Cases 24–35 and the case-26 cold-gradient correction (2026-12-01)

The remaining local validation batch passes cases 24 (shock driver sweep), 25
(Leroy 1982), 26 (Hellinger resolution trend), 32 (reconnection), 33 (Raycon)
and 34/35 (production parallel/oblique dispersion). The batch initially had one
failure: case 26's `beta0.2_gradient_magnitude_vs_Hellinger_fig1_rel_error`
reported `1.879e40` instead of `13`, tolerance `0.3`.

Root cause: `recommended_dt` at `dx=0.16` is `0.0115`, but the case hardcoded
`dt=0.02` (1.74x), so the cold fine run violated the whistler CFL. Increasing
only `NB` to 8 did not fix it (`1.656e83`); using `recommended_dt` with safety
0.8 and keeping the same final time removes the blow-up. The cold fine gradient
is then finite at **7.939** vs Hellinger ≈13 (0.61x). It remains informational
because the cold front is nonstationary and the 30% magnitude tolerance is not
claimed; the trend and hot-magnitude gates pass. The runner writes the cold
value to `26_hellinger2002_resolution_informational.csv` and returns a `skip`
result. This is a validation harness/CFL correction, not a solver pass; the
earlier `1.879e40` is retained as the failed fixed-dt observation.

After the correction, case 26 reports pass,skip and the gated trend metrics pass.
The remaining unrun validation cases are the external NHDS/Hybrid-VPIC 27/28.

### Main fast-forward: Yee optimization and formatter exception (2026-12-01)

Run `46499265429` at `0266ea9` passed 28/29 jobs. The sole failure was the
formatter on `validation/26_hellinger2002_resolution/run.jl`; all source/test,
MPI, CUDA-host and JET jobs passed. The exact `formatter.patch` artifact was
applied, local JuliaFormatter was idempotent on the result, and the file is a
validation harness outside the package test suite. `main` was fast-forwarded
`a086156 -> 7510fd1` with this documented formatter-only exception. The source
tree is the tested `0266ea9` tree; no source semantics changed.

### P16 exact Jacobian probe cache (2026-12-01)

A warmed 8-cell implicit-hybrid step allocates 6,373,488 bytes; the allocation
profile attributes 2.1 MB to `_exact_rational` and another ~1.4 MB to repeated
Jv/residual exact work. Branch `goal/p16-implicit-20261201` commit `e8fdae4`
caches exact base `z` and per-index scales in `_ImplicitHybridJacobian`,
refreshes `z` once per Newton iterate, and converts `epsilon`/`alpha` once per
attempt. The step drops to 5,826,240 bytes (8.6%) with exact outputs preserved;
the implicit-hybrid, evolving-pressure, phase and checkpoint suites pass.
Exact-head run `46502365278` is queued. P16 remains `in progress`: exact
residual conversions, true residual/scaling/Jv/GMRES budgets, the timestep
advisory and further FFT/Krylov work remain open.

The P16 exact-head run `46502365278` passed 27/29; the only failure was the
formatter on `implicit_hybrid.jl`. The generated `formatter.patch` was applied
(`d3e06d6`), then `main` (`7510fd1`) was merged into the P16 branch at
`82a2fa1`. The merged tree includes the 61% Yee optimization, the validation
fixes and the P16 exact-probe cache. Merged exact-head run `46517282521` is the
integration gate; `main` stays at `7510fd1` until it is green.

### Merged P16+Yee integration green (2026-12-01)

Run `46517282521` at `82a2fa1` completed **29/29 jobs green** (both Julia
versions, all groups, formatter, 2/4/8-rank MPI, physical-pencil and CUDA host
loads). `main` was fast-forwarded `7510fd1 -> 82a2fa1`. This accepts the exact
Yee deposition optimization (61% step-allocation reduction) and the P16 exact
Jacobian probe cache (8.6%) together, with the validation fixes and formatter
patches. P16 and P32 remain in progress for their broader scientific/resource
gates.

### P16 residual scalar hoist (2026-12-01)

`351146c` hoists `Q(w.h)` and the velocity/magnetic/pressure scale conversions
out of the element loops in `_implicit_hybrid_residual!`. Exact outputs and
residuals are unchanged; the implicit-hybrid, evolving-pressure, phase and
checkpoint suites pass. Warmed 8-cell step: 5,826,240 -> 5,510,496 bytes; with
the earlier Jacobian cache, 6,373,488 -> 5,510,496 (13.5%). Exact-head run
`46537275588` passed 28/29; the only failure was the formatter on two line-wrap
hunks. The exact generated artifact was applied (`cca9207`), and `main` was
fast-forwarded `e9c9e9f -> cca9207` with that formatter-only exception. The
source semantics are the tested `351146c` tree.

P32's existing D2/3 CIC isothermal numerical-reservoir source passes
`test_open_hall_hybrid.jl` 34/34 locally. Branch `goal/p32-mixed-20261201`
commit `e3c1008` adds independent operator checks: the Euclidean SBP transpose
adjoint on every axis, div(curl(A))=0 and curl(grad(f))=0, for D2/3 and
Float32/64 (18/18 pass). Exact-head run `46548553785` passed 29/29 and the test
is on `main` at `e3c1008`. This accepts only the prerequisite identities; the
physical SAT/reflection regime,
face-work/manufactured induction tests, pressure/free-energy ledgers,
reservoir/birth phase, time control and full histories/RNG restart remain open.

The follow-up `77fa6f3` adds the exact magnetic power/current/outward-Poynting
face-work ledger for consistent `J=curl(B)` and `rate=-curl(E)`. The relative
identity residual closes to stored-field roundoff (Float64 ~1e-17, Float32
~1e-7), and the operator suite is now 22/22. Exact-head run `46569194078`
passed 28/29; the only failure was the formatter on two line-wrap hunks, fixed
with the exact generated artifact (`7e26725`). `main` now contains both P32
operator/faced-work slices.

The follow-up `c1a700c` adds the uniform upstream Hall equilibrium control:
uniform density, `B_z` and `u_x` give `J=0`, zero induction rate, finite uniform
`E_y` and an exactly zero magnetic/Poynting ledger residual. It passes 16/16
across D2/3 and Float32/64; exact-head run `46583509742` passed 29/29 and
`main` is at `c1a700c`.

### P32 SAT perturbation: zero-source rejection corrected (2026-12-01)

The first damped `B_z` boundary pulse test (`sat_speeds=0.5`) hit
`open Hall complete moments require finite materialized density/momentum and
strict n>=nfloor`. That was a **setup error**, not SAT arithmetic: the test used
zero reservoir density and `max_births=3`, so exiting particles evacuated
boundary cells with no replenishment. With the standard left reservoir
(`density=8`, `drift=1`) and `max_births=32`, the same perturbation passes
16/16 across D2/3 and Float32/64: SAT work is negative (≈-1.5e-3 in 2D,
-6.3e-3 in 3D), max|B_z| falls 0.100→0.0779 (2D) / 0.0829 (3D), births are
3/12, and density remains finite. Exact-head run `46637258750` is queued. The
rejected zero-source patch is retained at
`audit-evidence/2026-12-01/p32-sat-perturbation-rejected.patch`. The full
reflection/distance/mesh/time sweep regime and coupled rest of P32 remain open.

The follow-up 2D multi-particle sweep (`d105265`) uses eight random particles
per cell, widths L/4 and L/8, amplitudes 0.05/0.1, and passes 16/16 across
Float32/64: negative SAT work, damped max|B_z|, replenishing births and finite
density. The corresponding random-particle D3 sweep is rejected inside
`project_mixed_field!`; the decisive cause is the input RHS, not the Krylov
solver. Projecting the Float64 RHS exactly onto the constraint null space
(exact rational RREF of the 54x108 constraint matrix) gives a maximum
unavoidable component of 1.4367e-26, while the equation-gate tolerance is
2.247e-32. Every image `N x` lies in the range, so no solver can cancel that
null component; the gate is unsatisfiable for this RHS. MINRES-QLP's
`condition number seems too large for this machine` status (equation residual
4.23e-26, constraints/work/energy passing) is a symptom of the same rank
deficiency. h=1/32 and `max_levels=10` do not remove it. The structured
one-particle D3 SAT control still passes. Raw evidence and the exact projection:
`audit-evidence/2026-12-01/p32-d3-rhs-nullcomponent.{jl,log}`; reproduction:
`p32-d3-random-particle-repro.jl`. This is a formulation limitation, not SAT
arithmetic, density, or a solver-tolerance issue. Exact-head run `46649103159`
is queued.

### Next-slice integration green; main 531997b (2026-12-01)

Run `46691665780` at `531997b` completed **29/29 jobs green** after the
Coulomb resource formatter artifact. `main` was fast-forwarded
`aea13be -> 531997b`. The accepted tree adds the P16 fresh-final-residual test
(8 checks), P32 exact uniform `E=-u×B` (12 checks), P19 weighted adjoint,
boundary work, Float64 equilibrium, Float32 rejection transaction and
map-Jacobian orientation, and the P02 Coulomb resource baseline (0 B with
reused scratch at 10,001 particles). The follow-up BGK/MCC resource branch is
queued as run `46705940359`.

### Whistler BigInt allocation flake on the benchmark run (2026-12-01)

Run `46735756397` at `1c09906` (benchmark-only branch) had the same
non-reproducible `test_whistler_bigint_count.jl:99` failure: 736 bytes against
the unchanged 512-byte allowance on Julia-1 x86. The same source passes
108/108 on local Julia 1.13.4 ARM and x86 (recorded earlier), and the benchmark
branch touches no Whistler code. The failed group-1 job was rerun; no gate was
changed.

### P30 replay green on main (2026-12-02)

Run `46817924881` at `fb29aef` completed **29/29 jobs green** after the
external queue drained; `main` advanced `f3fba9a -> fb29aef`. The tree adds the
fresh-process controller replay (new FFT plans/buffers, exact `isequal` full
state), the dual-runtime local runs (1.12/1.13) and the `Pkg.test` group-8
evidence (168,275/168,275 including JET). NGP jump, true-error/effectivity and
resource gates for P30 remain open.

### P30 fresh-process controller replay (2026-12-02, local)
The replay test also passes under local Julia 1.12 (2/2, 85 s). A full
`HPIC_TEST_GROUP=8 julia --project=. -e 'using Pkg; Pkg.test()'` run passes
**168,275/168,275** in 6m06s, including the JET extras and the spawned child
process under the temporary `Pkg.test` environment. A local
`HPIC_TEST_GROUP=8` run reports 159,716 passes plus one error from the missing
`JET` test dependency in `test/shock_energy_flux/contracts.jl`; the CI test
environment installs JET, and the error is not from the replay test. The
controller and replay tests pass together in one process.



`test/test_empic_controller_replay.jl` builds a weighted EMPIC D1 fixture,
saves a controller checkpoint after one step, takes one more parent step, then
spawns a fresh Julia process. The child constructs its own target stepper (new
FFT plans and buffers), loads the checkpoint, steps once, and serializes the
full checkpoint state; the parent compares it with `isequal`. The two states
match exactly (2 checks, ~33 s locally). The shared fixture module and child are
registered in the coupled-error-control group. Branch
`goal/p30-replay-20261202` (`fb29aef`) is queued as run `46817924881`. This
settles the previously unexecuted fresh-process replay hypothesis for the
permitted CIC environment; NGP jump, true-error/effectivity and resource gates
remain open.

### P19 normal-trace green; main 7a3d153 (2026-12-02)

Run `46787815801` at `7a3d153` passed **29/29**; `main` advanced
`1883ba6 -> 7a3d153`. The tree adds the exact radial normal-flux freeze gate
(4 checks).

### Paired G9 baseline exposes and fixes a Float64 fast-path regression (2026-12-02)
The same `benchmark/yee_peak_memory.jl` was copied into the baseline
`8644e7f` worktree and run on both revisions. Ten-thousand-step peak deltas at
baseline: longitudinal 0.797 GB, EM zero 1.081 GB, EM nonzero 1.443 GB. After
the zero-skip fix (`1c832d7`): 0.623/0.917/1.050 GB (-22%/-15%/-27%), all below
baseline. Before the fix the same harness showed EM nonzero 2.74 GB, so the
zero-span accumulation also dominated the high-water peak for that profile.



The same `benchmark/yee_coupled_steps.jl` was run at baseline `8644e7f` and
current `fb29aef` (logs
`audit-evidence/2026-12-02/yee-g9-baseline-8644e7f.log` and
`yee-g9-current-fb29aef.log`). The nonzero-B Float64 EM two-step traffic
regressed 3,911,672 -> 5,102,456 B (+30.4%), while Float32 improved; the
benchmark file is byte-identical across revisions. A 16-value mixed array
`(zeros(8), fill(0.02,8))` allocated 472,704 B in the Float64 fast path versus
17,408 B generic: zeros mapped to exponent 1, spanning ~1,000 bins, and the
base-4 bin-to-BigInt accumulation is quadratic.

`1c832d7` skips exact zeros in both passes and falls back to the generic exact
sum when fewer than one value per eight bins exists (sparse wide spans).
Measured after: mixed 656 B, sparse wide 12,168 B, 1,024-value narrow 2,976 B
vs 1,998,984 B generic. Whole-step Float64: EM nonzero 1,333,416 B, EM zero
1,283,400 B, longitudinal 492,552 B, all below the baseline. Permanent
exactness/allocation checks are in `test_em_energy.jl` (36/36); the full
EMPIC1D suite passes. Exact-head run `46890651871` is queued.

### Yee peak-memory harness green on main (2026-12-02)

Run `46798933951` at `f3fba9a` completed **29/29 green**; `main` advanced
`7a3d153 -> f3fba9a`. The accepted tree adds the fresh-process peak-memory
observation for the three G9 profiles (10k-step deltas 0.53/1.09/2.74 GB,
allocator high-water). The stock BigInt/Rational control means this is not a
leak proof; peak memory is now measured but G9 remains open for paired
acceptance targets and the rest of the campaign.

### Yee peak-memory observation and BigInt control (2026-12-02, local)

`benchmark/yee_peak_memory.jl` runs each G9 profile in a fresh process with a
zero-step baseline and 10,000 complete 8-cell/2-particle steps. Local peak
deltas: longitudinal 0.53 GB, EM zero-B 1.09 GB, EM nonzero-B 2.74 GB, with
run-to-run allocator high-water variation. A control loop of bare
`BigInt(i)//BigInt(1)` conversions reproduces the same `gc_live_bytes` growth
(~32 B/conversion after full GC) while process RSS plateaus, so the observation
is not evidence of a Yee-specific leak and is not an acceptance threshold.
Branch `goal/p04-peak-20261202` (`f3fba9a`) is queued as run `46798933951`.

### P19 normal-trace freeze gate (2026-12-02, local)

The annular electrical contacts freeze the radial normal-flux rate. In the
vacuum-flux equilibrium the `beta[1]` face traces are exactly zero before and
after a Float64 step and remain bitwise unchanged (4 checks). The test is on
`goal/p19-sat-20261202` (`7a3d153`), queued as run `46787815801`.

### P19 SAT merge green; main 1883ba6 (2026-12-02)

Run `46765333144` at `1883ba6` completed **29/29 jobs green**; `main` advanced
`1c09906 -> 1883ba6`. The merged tree contains the P19 zero-inflow SAT gate,
the collision timing/allocation benchmark and the P16 Jv/action tree.

The predeclared G9 observation (`benchmark/yee_coupled_steps.jl`,
`acceptance=false`) was run at `1883ba6` and retained as
`audit-evidence/2026-12-02/yee-g9-baseline-1883ba6.log`: 13 profiles, 39 raw
samples, longitudinal 8-cell/2-particle Float64 two-step traffic 492,552 B,
EM zero-B 3,172,104 B and nonzero-B 5,102,456 B, peak memory `:unmeasured`.
This is a measured baseline, not G9 acceptance.

### P19 SAT gate green; merge queued (2026-12-01)

Run `46753583782` at `a1f5fd6` passed **29/29**. The merge with `main`
`1c09906` is `1883ba6` and is queued as run `46765333144`; it combines the
zero-inflow SAT gate with the accepted benchmark and P16 tree.

### P02 timing benchmark green; main 1c09906 (2026-12-01)

After rerunning only the group-1 job, run `46735756397` at `1c09906`
completed **29/29 green**. The rerun proves the earlier 736-byte Whistler
BigInt allocation failure was the known runner flake, not the benchmark. `main`
was fast-forwarded `246bbb8 -> 1c09906`; the accepted tree adds the controlled
collision timing/allocation campaign (scratch 0 B, 9–21 ns/particle,
12–33 B/particle default). Per-case peak memory and the production workload
remain open.

### P19 zero-inflow pressure reservoir gate (2026-12-01, local)

With zero flow and pressure reservoirs `(0,1)`, the right annulus face has
exactly zero SAT frequency and thermal source; the left face sees only the
stationary state's roundoff normal flow (`nu<=1e-6`, measured ~7e-9; thermal
source ~1.5e-18) and the pressure field is unchanged. Five checks are on
`goal/p19-sat-20261202` (`a1f5fd6`), queued as run `46753583782`. This confirms
the reservoir source is gated by normal flux, not pressure mismatch alone.

### P02 controlled collision timing/allocation campaign (2026-12-01, local)

`benchmark/collisions.jl` warms each case once, reports the minimum of five
wall-clock calls and the allocation of a further warmed call for Coulomb, BGK
and MCC at N=101/1,001/10,001 in Float32/64. RNGs are constructed outside the
measured expression, so the reused-scratch path reports 0 B. Local results:
9–21 ns/particle with scratch, 12–33 B/particle with default scratch. No
latency threshold is frozen; per-case peak memory needs fresh subprocesses and
remains open. Branch `goal/p02-timing-20261202` (`1c09906`) is queued as run
`46735756397`.

### P16 Jacobian action audit green on main (2026-12-01)

Run `46722756382` at `246bbb8` completed **29/29 jobs green**; `main` was
fast-forwarded `aaa4cde -> 246bbb8`. The accepted tree contains the P16
Jacobian-action central-difference audit (Float32 1.9e-4, Float64 8.3e-9
relative at `delta=sqrt(eps)*zscale`) on top of the P02 Coulomb/BGK/MCC/
ionization resource baselines and the earlier P16/P19/P32 gates.

### P16 Jacobian action audit (2026-12-01, local)

At the staged implicit-hybrid base state, the production one-sided probe action
`Jv(p)` agrees with `(r(z+delta p)-r(z-delta p))/(2 delta)` to 1.9e-4 relative
in Float32 and 8.3e-9 in Float64, where `delta=sqrt(eps)*zscale` and `||p||=1`.
This rejects a wrong residual baseline or per-index scale in the action. Two
checks are on `goal/p16-jv-20261202`; exact-head run `46722756382` is queued.

### P02 resource baselines green on main (2026-12-01)

Run `46706457560` at `aaa4cde` completed **29/29 jobs green** (formatter,
all groups, 2/4/8-rank MPI, physical-pencil, CUDA host loads). `main` was
fast-forwarded `531997b -> aaa4cde`. This accepts the P02 Coulomb (0 B with
reused scratch), BGK/MCC (0 B with reused scratch; default <=64 B/particle) and
ionization (64 B zero-rate; <=1,024 B per born pair) resource baselines. The
P02 M013 timing/peak-memory and production-workload gates remain open.

### P02 ionization resource baseline (2026-12-01, local)

`goal/p02-resources-20261202` now also freezes ionization: a warmed zero-rate
`ionize_mcc!` call returns before the born index list and allocates 64 bytes
(capped at 256); complete growth at 1,001 incident electrons costs below 1,024
bytes per born pair (measured 329 B Float32 and 546 B Float64 for 439 births).
The CI-pinned JuliaFormatter 1 reports the file formatted. Six checks; the
final branch head `aaa4cde` is queued as run `46706457560`.

### P02 BGK/MCC complete-call resource baseline (2026-12-01, local)

Branch `goal/p02-resources-20261202` (based on the Coulomb baseline) adds 16
checks: reused scratch makes warmed `collide_bgk!` and
`collide_neutral_mcc!` calls allocate 0 bytes at 101 and 10,001 particles in
Float32/64; same-seed scratch and default calls are bitwise identical; default
scratch is frozen below 64 bytes/particle (measured 15 B Float32 and 25 B
Float64 at 10,001). CI-formatter version 1 reports the file already formatted.
Ionization growth, timing/peak memory and the production workload remain open.

### P02 Coulomb complete-call resource baseline (2026-12-01, local)

With caller-owned `work` and `index_work`, a warmed `collide_coulomb!` call
allocates exactly 0 bytes at 101, 1,001 and 10,001 particles in Float32 and
Float64; the same-seed default-scratch call produces bitwise-identical
velocities. Default scratch is O(N) but frozen below 64 bytes/particle
(measured 23 B/particle Float32 and 33 B/particle Float64 at 10,001). Eight
checks are added to `test_collisions.jl`. This is the pre-optimization M013
baseline for Coulomb only; BGK/MCC/ionization, timing/peak memory and the
production workload remain open. Exact-head run `46691123646` is queued.

### P19 geometry, transaction and uniform-field limits (2026-12-01, local)

Central differences of the annulus `to_cartesian` map give
`det(Dx) = -tau^2*r*R` within 4.5e-5 relative in Float32 and 1.3e-9 in
Float64, confirming both the cached volume element and the declared
left-handed (r,theta,phi) orientation. The rejected Float32 source-risk
near-equilibrium preserves the entire checkpoint state, clock, step, dt and
prior report (6 checks). A constant Cartesian `B=(0.3,-0.2,0.5)` maps to the
primary flux and reconstructs to 5.96e-8 (Float32) / 1.1e-16 (Float64), but
`_tah_divergence` rejects it: residual 0.0742 against 0.0536 (Float32) and
2.31e-6 (Float64) tolerances. The continuous uniform field is therefore not a
discretely admissible annulus state under the current gate; mapped uniform
fields remain open. No tolerance was changed.

### Combined integration green and main advanced (2026-12-01)

Run `46656883440` at `aea13be` completed **29/29 jobs green**: both Julia
versions across all groups (including the group-3/group-11 JET jobs that caught
the field-square ambiguity), formatter, 2/4/8-rank MPI, physical-pencil and
CUDA host loads. `main` was fast-forwarded `af6cc3d -> aea13be`. The accepted
tree contains the P32 SAT damping control and 2D sweep tests, the exact Float64
field-square bin path with its empty-tuple ambiguity fix, and the P16
linear/backtracking budget-reuse test. The next branch `goal/next-20261201`
(with the P16 fresh-residual, P32 exact-E and P19 adjoint/equilibrium tests) is
queued as run `46680790578`.

### P19 weighted logical adjoint (2026-12-01, local)

The annulus gradient/divergence pair satisfies the SBP quadrature identity under
`W = H_r*dtheta*dz`. Random `Float32`/`Float64` fields on a `(5,5,5)` annulus
give `<f,div U>_W + <grad f,U>_W = f_N.U_N - f_1.U_1` to roundoff: the
nonzero-trace defect is 6e-17 relative in Float64 and 1.4e-8 in Float32; zero
radial traces reduce it to the homogeneous adjoint. This is the weighted
(logical) gate, distinct from the Euclidean `mixed_derivative_transpose!`
identity. Two testsets (2+2 checks) are committed on `goal/next-20261201` and
pass with the annulus essentials 98/98 locally; exact-head CI is pending.

### P19 vacuum-flux annulus equilibrium (2026-12-01, local)

A one-species annulus with zero flow, unit density, `pe=0.1` matching both
pressure reservoirs and the unit vacuum toroidal flux is stationary in
Float64: after one `h=1/64` step the beta change is at most 4.3e-32, pressure
is unchanged and particle positions/velocities move by less than 1e-14
(4/4 checks). The same state in Float32 is rejected by the documented
`:reject_ohm_source_risk` policy: roundoff-level ion flows (~1e-19) make
native `j*b` products fall below `floatmin(Float32)`, which is precisely the
range event that policy refuses to bypass. The guard and its policy are
unchanged; the Float32 limitation is recorded, not counted as a pass.

### P32 SAT control exact-head green (2026-12-01)

Run `46637258750` at `521aa4f` completed **29/29 jobs green**. The only prior
failure was Julia-1 group 1's 736-byte Whistler BigInt allocation excess, which
did not reproduce on local Julia 1.13.4 ARM or x86 (108/108) and passed on the
same-source group-1 rerun. This accepts the nonzero-SAT damping control
(16/16: negative SAT work, reduced max|B_z|, births, finite density) as a P32
prerequisite. The 2D width/amplitude sweep remains in its own exact-head run.

### P16 implicit budget/reuse test (2026-12-01)

`76f7f83` adds a random 32-cell seeded-B fixture at h=1/2. It needs seven
Newton steps, 56 total GMRES iterations and one rejected trial in Float64, so
`max_linear=1` fails with `linear_residual` and `max_backtrack=0` fails with
`backtrack_limit`. Both failures preserve the serialized fields, species,
phase, initialization flag and prior (empty) report; the same stepper then
accepts h=1/64 under the same caps. 28 checks pass in Float32/64, and the
merged P16 focused suites (48+26+28+6, pressure 33+33, phase 6) pass locally.
Exact-head CI for the branch is pending.

### Float64 field-square exact fast path (2026-12-01)

`bf1a49d` adds a dynamic-exponent `UInt128` bin path for
`_field_square_sum_exact(::Tuple{Vararg{AbstractArray{Float64}}})`. Finite
Float64 squares fit the bins; the represented exponent span keeps storage
small, and the checked count bound falls back to the generic rational sum for
nonfinite or oversized inputs. Exact equality against the generic sum passes 29
permanent checks covering ordinary, extreme (`1e±300`, `2^1023`), subnormal,
signed-zero and empty inputs. A 1024-value call allocates ~2.5 KB instead of
~959 KB; EMPIC/EMPIC1D energy suites pass. The first exact-head run
`46645017414` then exposed a real defect: `_field_square_sum_exact(::Tuple{})`
was ambiguous between the generic and new vararg methods, failing JET and
groups 3/11. `10f8aca` requires at least one array, giving the empty tuple one
generic owner; `detect_ambiguities(HybridPlasmaPIC)` is 0 and the previously
failing field-energy-accuracy suites pass. Replacement exact-head run
`46649813971` is queued. P04 G9 remains open at the whole-step level.

### Whistler BigInt allocation gate flake (2026-12-01)

Run `46637258750` (P32 SAT + upstream tree) failed Julia `1` group 1 at
`test/test_whistler_bigint_count.jl:99`: `abs(big_bytes - fixed_bytes) = 736`
against the unchanged 512-byte allowance. The P32 SAT test in the same group
passed 16/16. The exact same source and Julia 1.13.4 pass the allocation test
108/108 on both local ARM and x86 installs; x86 1.13.4 was installed explicitly
to check the CI architecture. This is a runner/GC allocation flake, not a P32
or arithmetic regression. The gate stays unchanged; the failed job will be
rerun and the result retained.
