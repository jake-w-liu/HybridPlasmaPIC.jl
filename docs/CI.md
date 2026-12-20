# Hosted verification

CI runs on GitHub-hosted Ubuntu runners. Julia is not run on the development
machine. The [main workflow](../.github/workflows/HybridPlasmaPIC-CI.yml) queues
on each push and pull request and also supports manual dispatch. Six manual workflows
provide focused checks, CUDA device coverage and diagnostics.

## Main workflow

| Job | Matrix | What it runs |
|-----|--------|--------------|
| `test` | Latest stable Julia 1.x × groups 1–16 | `Pkg.test()` with `HPIC_TEST_GROUP` set to the group |
| `mpi-smoke` | Latest stable Julia 1.x × 2, 4, 8 ranks | [`tools/ci_mpi_smoke.jl`](../tools/ci_mpi_smoke.jl) `core`, then `pressure` |
| `distributed-fft` | Latest stable Julia 1.x × 2, 4, 8 ranks | [`tools/ci_distributed_fft.jl`](../tools/ci_distributed_fft.jl) `prepare`, `core`, `metadata` |
| `distributed-models` | Latest stable Julia 1.x × 2, 4, 8 ranks | the same launcher with `prepare`, `models`, and `models-extended` at 2 ranks |
| `cuda-host` | Julia 1.13 with CUDA.jl 6.4.1; latest Julia with CUDA.jl 6.x | loads the CUDA extension without a GPU and runs `test/test_cuda_hybrid_host.jl` and `test/test_cuda_mpi_electrostatic_host.jl` |
| `format` | Latest stable Julia 1.x | JuliaFormatter 1 on the whole repository; uploads `formatter.patch` on failure |

Julia 1.13 is the minimum supported version. The 28 jobs comprise 16 package
groups, 3 MPI smoke runs, 3 distributed FFT runs, 3 physical-pencil model runs,
2 CUDA host checks and 1 formatter check. Each test job retains its log.

**Package groups.** [`test/runtests.jl`](../test/runtests.jl) defines the 16
groups as contiguous file lists balanced by measured CI time. With
`HPIC_TEST_GROUP` unset or `all`, every group runs in the original include
order (`HPIC_TEST_ORDER`). Any value other than `all` or 1–16 is an error.
Group 3 uses two Julia workers to compare parallel BigFloat radiation decay
with a serial MPFR reference. The directed-rounding cases run serially. Group 11
holds the Aqua (`test/test_quality.jl`) and JET (`test/test_jet.jl`) gates.
Both analyzers are imported unconditionally from the test target, so a missing
or broken analyzer fails the job; it does not skip. The JET report budget is
`JET_TOTAL_BASELINE` in `test/test_jet.jl`. The restart suite is split across
group 7 (scalar hybrid and electrostatic), group 14 (electromagnetic, Hall,
collections, particle storage, clocks) and group 15 (configuration ownership,
publication, serialization, scalar factors). Group 16 holds the newest serial
regression files, so their failures stay isolated from the older groups.

Step time limits in the MPI jobs are hang guards, set to about three times
the slowest measured step: hosted runners ran identical MPI work up to 2.8
times slower than on other runs (2026-12-04).

**MPI smoke.** Each rank uses one Julia thread and one BLAS thread. `core`
runs `test/test_mpi_multirank.jl --core-only` (limit 20 min, 45 min at 8
ranks). `pressure` runs `test/test_evolving_pressure_mpi.jl` (limit 20 min)
and still runs after a core failure, so both results are reported. Running
`test/test_mpi_multirank.jl` directly without `--core-only` runs both suites.

**Distributed FFT.** `prepare` builds a separate environment with MPI, FFTW,
PencilArrays and PencilFFTs and the package in development mode. `core` runs
`test/test_distributed_fft_core.jl` and `metadata` runs
`test/test_distributed_metadata_alias.jl`, each in its own MPI launch
(core 45 min and metadata 30 min at 8 ranks, 20 min otherwise). Metadata runs after a core
failure; the job stays red. `test/test_distributed_fft.jl` includes both files
for the single-process package suite.

**Physical-pencil models.** `models` runs `test/test_distributed_models_core.jl`
(limit 90 min at 8 ranks, 45 min otherwise) and `models-extended` runs
`test/test_distributed_models_extended.jl` at 2 ranks only (limit 45 min).
The extended file checks how each feature composes with MPI, which one real
multi-rank layout shows; the 2/4/8 layout coverage is in the core file. Setup gets
30 min at each rank count. Both files are
MPI-only and are not in any package group. The core file builds charged
electrostatic, electromagnetic and isothermal hybrid models and vacuum Maxwell
fields on real PencilArrays. It checks that an invalid step or a corrupted rank
file on one rank fails on every rank and leaves all state unchanged,
save/load/continuation, a thin unequal-pencil case with periodic corner
migration, and restart across rank layouts for the electrostatic, Maxwell,
EMPIC and hybrid models.
The extended file adds staggered derivatives, fixed EMPIC populations,
collisional hybrid closures, collision streams across rank layouts and the
mixed Hall controller. Shared fixtures live in
`test/distributed_model_helpers.jl`. The model guides describe the contracts:
[ES](DISTRIBUTED_ELECTROSTATIC_IMPLEMENTATION.md),
[EM](DISTRIBUTED_EMPIC_IMPLEMENTATION.md),
[hybrid](DISTRIBUTED_HYBRID_IMPLEMENTATION.md),
[Maxwell](DISTRIBUTED_MAXWELL_IMPLEMENTATION.md).

The launcher takes a mode, an environment directory and a rank count of 2, 4
or 8. Run `prepare` once, then any other mode against the same environment:

```sh
julia --project=. tools/ci_distributed_fft.jl prepare "$RUNNER_TEMP/distributed-env" 2
julia --project=. tools/ci_distributed_fft.jl models  "$RUNNER_TEMP/distributed-env" 2
```

**Queue policy.** Each branch and pull request has its own automatic queue.
The running suite finishes. A newer push replaces the pending revision under
[GitHub's single-pending concurrency policy](https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/control-workflow-concurrency).
Manual runs use their own run IDs. A superseded revision has no qualifying
result. Match the successful run's commit to the published revision.
The Julia cache action sets `delete-old-caches: 'false'` because the
read-only token returns HTTP 403 on post-job cache deletion.

## Manual workflows

[Implementation essentials](../.github/workflows/implementation-essentials.yml)
runs one named suite of existing test files on the latest stable Julia 1.x,
with a default 30-minute job limit. The suite map is in the workflow file. One outer
testset collects failures so later files still run, while the job still fails.
Some suites also run a benchmark or a historical-checkpoint check and upload
its log. `electromagnetic-species` includes the long legacy EMPIC wave files
and can reach the time limit; use `electromagnetic-continuity` for a focused
continuity check and the [complete-call comparison](../benchmark/empic_continuity.jl).
`electromagnetic-mixed-modes` checks the [two-wave reference](../benchmark/empic_mixed_modes.jl)
and saves the eight isolated process measurements in `empic-mixed-modes.log`.
`yee-layers` runs the [vacuum packet campaign](../benchmark/yee_layer_characterization/README.md).
Select `layer_case=normal` for the eleven normal cases. The three baseline
models, four wavelength and depth variations, fine mesh and three grid, taper
and padding checks run in four separate jobs with independent CSVs and logs. Oblique and corner cases
each run individually.
`coupled-empic` also runs the [two-population effectivity campaign](../benchmark/empic_effectivity.jl).
`coupled-range` runs [complete coupled calls](../benchmark/empic_coupled_range.jl)
near both ends of the exponent range in fresh processes. It compares them
with an exactly scaled ordinary run, checks restart and saves time,
allocation and process peaks in `empic-coupled-range.log`.
`electron-transport` compares drag, inertia, tensor work and limited heat with
five independent references and saves one log for each.
`planar-ngp` checks the controller and [signed jumps, calendars and replay](EMPIC_COUPLED_ERROR_CONTROL.md#planar-jump-and-calendar-campaign)
in both precisions. The artifact includes `planar-ngp-calendar.log`.
`checkpoint-migrations` exercises serial raw and archive readers for
EMPIC collections, adaptive open Yee and periodic implicit Yee.
`mpi-reference` checks migration, host staging and checkpoint readers, then
uses the same two-rank core and evolving-pressure launchers as the full
matrix. Four- and eight-rank acceptance remains in the full workflow.
`pencil-models` runs the physical-pencil model lifecycles, including live
transfers between process grids, at two, four and eight ranks.
`pencil-models-extended` runs the extended file at the same rank counts, with
its collisional and other files and three mixed Hall groups (fields, controller,
boundaries with injection) in separate jobs.
`pencil-models-mixed-hall` runs only the three mixed Hall groups. A rank that exceeds
`MPI_RANK_TIMEOUT` seconds prints its stack and fails the job.
Both workflows set `MPIR_CVAR_CH4_PROGRESS_THROTTLE=1` with a count of 0, so that a
waiting MPICH rank yields its core after every failed poll. On a 4-core runner one
Allreduce on 8 ranks took 7.6 ms without it and 9.2 µs with it; 4 ranks stayed at 0.4 µs.
`mpi-oversubscription` repeats that [measurement](../benchmark/mpi_oversubscription.jl).
The [two-rank migration comparison](../benchmark/migration_allocations.jl)
checks the complete records and allocation costs against `89657ff2`.
Its measurements are in `mpi-migration-allocations.log`.
The `format-candidate` choice runs JuliaFormatter 1 on the latest
stable Julia 1.x and uploads the exact patch as `formatter-candidate-<sha>`; apply that
patch rather than formatting locally.

`collision-resources` has 60 minutes for single-threaded paired collision calls,
the collision regressions and a controlled comparison with the
pre-optimization implementation. `collision-peaks` compares process memory
on both revisions in one job per precision and saves every observation in
`collision-peak-memory.log`. `exact-moments` [compares exact particle moments](../benchmark/exact_moment_costs.jl)
with their rational sums and requires identical results. `package-load` locates a package-loading increase:
it [loads the package](../benchmark/package_load_memory.jl) at eight evenly spaced
revisions, or at those named in `load_revisions`, on one runner and reports memory
and image sizes without a gate. For the first and last revision it also lists what each
direct dependency adds in memory, load time and compilation. Both memory probes give every revision the
[environment of the candidate](../benchmark/shared_environment.jl). The [collision guide](LOCAL_COULOMB.md) defines
the workloads and gates.

`energy-resources` runs the [energy comparison](EVOLVING_ELECTRONS.md#energy-budget-measurements)
on 64-bit Linux. Select `energy_matrix` to run one set of profiles after the
controls. The 120-minute limit includes compilation, tests and controls.
For `large-field`, three jobs each run the full controls and the 44 profiles
for one grid side with the same glibc mapping threshold on both revisions. The
artifact for each job retains all measured pairs in `energy-resources.log`.

`adaptive-composite-es` checks a [charged dielectric interface](ADAPTIVE_COMPOSITE_ELECTROSTATIC.md#charged-dielectric-interface)
and records the spatial and temporal errors, electrode work, material work
and mesh work in `adaptive-dielectric-mode.log`.

`flux-limited-conduction` checks [joint tensor transport](FACE_FLUX_LIMITED_ELECTRON_CONDUCTION.md#joint-tensor-reference).
The artifact includes spatial and entropy orders and cold-front receipts in
`limited-heat-reference.log`.

`implicit-hybrid-pressure` checks [thermal damping](IMPLICIT_HYBRID.md#coupled-thermal-damping)
and saves projected mode gains, observed orders, solve counts and oblique
Nyquist errors in `implicit-heat-mode.log`.

`implicit-yee-em` compares [charged 2D and 3D modes](IMPLICIT_YEE_EM.md#charged-transverse-mode)
with the exact midpoint and continuous phases. It records field and particle
errors, work, constraints and restart checks in `implicit-yee-em-mode.log`.
`implicit-yee-preconditioner.log` holds step times with and without the
[vacuum preconditioner](../benchmark/implicit_yee_preconditioner.jl).

`sheared-hybrid` measures [circular-mode errors](SHEARED_PERIODIC_HYBRID.md#circular-hall-mode)
and nonzero work on the periodic map in `sheared-hall-wave.log`.

`pencil-models-mixed-hall` also compares [projection, RK4 and ion step times](../benchmark/mixed_hall_projection.jl)
with the operators at `682e983b`, which transformed each derivative separately.

`shock-cn` compares [complete implicit shock steps](../benchmark/shock_cn_steps.jl) with
the first version of the solver and saves their times in `shock-cn-steps.log`.

`particle-accuracy` compares [kicks and hybrid steps](../benchmark/particle_kicks.jl) with
the revision before the per-particle first-order check in `particle-kicks.log`.

`toroidal-annulus` runs the [geometry and face-work campaign](TOROIDAL_ANNULUS_HYBRID.md#manufactured-annulus-geometry-and-face-work)
after the annulus and fusion regressions. The artifact includes the volume,
flux and radial induction errors in `annulus-geometry.log`.
An independent [guiding-centre campaign](TOROIDAL_GUIDING_CENTRE.md#independent-mirror-and-transit-reference)
records transit and bounce periods, invariant errors and replay outcomes
in `toroidal-bounce.log`.

`open-hall-hybrid` also times the [exact ion work](../benchmark/open_hall_pic_step.jl) before
and after its sums left rational arithmetic, in `open-hall-pic-step.log`. It runs the
[manufactured induction sweep](OPEN_HALL_HYBRID.md#manufactured-hall-induction)
after the open-boundary and limited-heat tests. The artifact includes the raw
and projected errors, divergence and face power in `open-hall-induction.log`.
The [finite-bath reference](OPEN_HALL_EVOLVING_PRESSURE.md#finite-bath-reference)
records pressure, gross heat, entropy and ion response for planar and
two-cell faces in `open-donor-reference.log`.

`slab-gyrokinetic` runs the [nonlinear wave](SLAB_GYROKINETIC.md#nonlinear-slab-wave)
after the slab and mirror regressions. The suite artifact includes the
phase and field orders, energy drift, midpoint replay and late rejection
in `slab-gyrokinetic-wave.log`. The separate spatial and quadrature
measurements are in `slab-gyrokinetic-refinement.log`.

[Resident CUDA device essentials](../.github/workflows/cuda-device-essentials.yml)
runs `test/test_cuda_hybrid_device.jl` on a self-hosted Linux x64 runner
labelled `cuda`. The hosted `cuda-host` job only loads the extension and
checks host-side admission; it does not execute device code. Metal tests run
on a Mac with `julia test/run_metal_backend.jl`. Accelerator acceptance needs
a run on the target GPU.

Two further manual workflows, `WhistlerAllocationDiagnostic.yml` and
`relativistic-normal-diagnostic.yml`, record diagnostic observations only and
are not acceptance gates.

The manual `source-coverage.yml` workflow runs the 16 test groups with line tracing and
merges the traces with [`tools/coverage_report.jl`](../tools/coverage_report.jl). Its
`coverage-report` artifact lists the definitions and line ranges in `src` that no test
ran. It sets no gate and does not trace MPI or device jobs.

## Acceptance and publication

- Keep every assertion and every numerical, resource, Aqua and JET gate. Do not
  drop ranks or tests, raise budgets or swallow exit codes to get a green run.
- In the implementation phase, review the source, update the tracker and
  push each completed change to `main`. GitHub starts the automatic workflow.
- After source implementation, run focused hosted suites and qualify the
  final published `main` SHA against its full workflow. Read the raw job logs.
  Let the automatic run register before dispatching the same ref and SHA.
- Report a billing or runner block only when GitHub's diagnostics show it. It
  never excuses a test failure.
- Record measured costs separately from functional results.

Current status: [package status](OPENCODE_PACKAGE_STATUS.md) ·
[exact-revision audit](DEEP_DEBUG_TRACKER.md#current-progress) ·
[qualification and publication steps](CLAUDE_HANDOFF.md#qualification-and-publication).

## Physics validation cases

The manual `validation-cases.yml` workflow loads every case under
`validation/`, then runs one group with a job per case. `wave` runs cases 38,
39 and 36. `oblique-damping` runs case 36 alone and
`kinetic-damping` runs case 37. `external` builds the pinned NHDS
and Hybrid-VPIC sources for cases 27, 39 and 28. Each job saves its
histories, receipts and build logs.
