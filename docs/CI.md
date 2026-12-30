# Hosted verification

The comprehensive regression suite runs on GitHub-hosted Ubuntu runners.
The [NVIDIA workstation](NVIDIA_HANDOFF.md) supplies additional physical
device tests, focused CPU and MPI checks and local benchmarks. The [main workflow](../.github/workflows/HybridPlasmaPIC-CI.yml) runs
for each push and pull request. Four further workflows are started by hand:
source coverage, benchmarks, validation cases and device tests.

## Main workflow

| Job | What it runs |
|-----|--------------|
| `Tests 1/8` to `Tests 8/8` | `Pkg.test()` on the latest stable Julia 1.x; the jobs share the test files, including Aqua and JET |
| `CUDA extension load` | loads the CUDA extension without a GPU, with CUDA.jl 6.4.1 on Julia 1.13 and with the latest 6.x on the latest Julia, and runs `test/device/cuda_host.jl` |
| `Formatting check` | JuliaFormatter 1 on the whole repository; a failure uploads `formatter.patch` |

Julia 1.13 is the minimum supported version.

**How the jobs share the tests.** [`test/runtests.jl`](../test/runtests.jl) lists
every test file. `HPIC_TEST_SHARE=K/N` takes every N-th file from the K-th on, so
a new file cannot be forgotten. In each job, `HPIC_TEST_PROCESSES=3` processes
work through the serial files. The files in `test/mpi` then run in one launch on
4 MPI ranks. The files of the models, integrators, initial conditions, ray tracing and MPI
spend most of their time on compilation, so they run with `-O0`. All others run at
the usual optimization level. The [test guide](../test/README.md) describes the suite.

**Start it by hand.** Without inputs, a manual run repeats the whole workflow on
the chosen branch. These inputs change it:

| Input | Effect |
|-------|--------|
| `files` | JSON list of test arguments, one job each, such as `["particles", "models/empic io"]` |
| `options` | Julia options of the tests, such as `--check-bounds=yes` |
| `processes` | number of processes for the serial files of a job |
| `checks` | also run the formatter and the CUDA jobs beside the selected files |
| `trial` | a failing test fails its job but not the run, so GitHub sends no mail |

```sh
gh workflow run HybridPlasmaPIC-CI.yml --ref main -f files='["models/empic"]' -f trial=true
```

**Queue policy.** Each branch and pull request has its own automatic queue.
The running suite finishes. A newer push replaces the pending revision under
[GitHub's single-pending concurrency policy](https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/control-workflow-concurrency).
Manual runs use their own run IDs. A superseded revision has no qualifying
result. Match the successful run's commit to the published revision.

## Source coverage and seeded faults

[`source-coverage.yml`](../.github/workflows/source-coverage.yml) traces the lines
that the tests run, for the whole suite or for chosen `files`. Its artifact
`coverage-report` lists the definitions and line ranges in `src` that no test ran
([`tools/coverage_report.jl`](../tools/coverage_report.jl)). The log of each job
also shows which lines each testset ran.

With `files` and `faults`, such as `40 src/models/hall_mhd`, a job changes 40
single expressions of the traced source, one at a time, and reports which faults
no test notices ([`tools/seeded_faults.jl`](../tools/seeded_faults.jl)). Traced
runs set no gate and stay green when a test fails, so read their logs. The
processes of a job share 14 GB. A fault whose process exceeds its part counts as
noticed by its memory. For the largest models set `processes` to 1.

## Benchmarks

[`benchmarks.yml`](../.github/workflows/benchmarks.yml) runs scripts of
`benchmark/` with their arguments, one job each. The header of each script states
what it measures. Commits in `baselines` are checked out into the directories
`baseline` and `baseline2`. Files that a script writes to `results` are kept.
The input `runner=ubuntu-24.04-arm` selects a machine with ARM processors.

```sh
gh workflow run benchmarks.yml --ref main -f baselines=14309937 \
    -f scripts='["particle_kicks.jl baseline"]'
```

These scripts need more than their name:

| Script | `baselines` | Other inputs |
|--------|-------------|--------------|
| `particle_kicks.jl baseline` | `14309937` | |
| `open_hall_pic_step.jl baseline` | `438544a3` | |
| `annulus_step.jl baseline` | `fe9b13d1` | |
| `shock_cn_steps.jl baseline` | `ce52836b` | |
| `exact_moment_costs.jl baseline` | `4750c104` | |
| `collision_comparison.jl baseline` | `143f2892` | |
| `collisional_hybrid_steps.jl baseline` | `ea3eb24b` | |
| `implicit_hybrid_steps.jl baseline` | `90dbfecb` | |
| `collision_peak_memory.jl Float64 baseline` | `143f2892` | |
| `energy_budget.jl baseline small` | `af1cff8b` | for `large-field`: `variables` with `MALLOC_MMAP_THRESHOLD_=1048576` and `ENERGY_SIDE` 32, 80 or 128 |
| `empic_continuity.jl baseline baseline2` | `c4421325 72b341d6` | second commit `e61cb75a` with `EMPIC_COMPARISON=zero-modes`, or `16062804` with `EMPIC_COMPARISON=plans` |
| `empic_mixed_modes.jl . Float64 residual large` | | also `Float32`, `correction` and `tiny` |
| `migration_allocations.jl baseline` | `89657ff2` | `ranks`: 2 |
| `mixed_hall_projection.jl current` | | `ranks`: 1, 2 or 4 |
| `pencil_operators.jl`, `pencil_pic_steps.jl`, `pencil_hybrid_step.jl`, `pencil_family_steps.jl`, `pencil_family_steps.jl streams` | | `ranks`: 4, or 8 to compare more layouts |
| `mpi_oversubscription.jl LABEL` | | `ranks`: 8; `variables`: `MPIR_CVAR_CH4_PROGRESS_THROTTLE=0` switches the throttle off |
| `package_load_memory.jl results` | | |
| `open_yee_plasma.jl bare`, `open_yee_plasma.jl layer` | | `options`: `--heap-target-increment=1G --gc-sweep-always-full` |
| `yee_layer_characterization/run.jl normal-base results` | | `options`: `--heap-size-hint=6G`; other [cases](../benchmark/yee_layer_characterization/README.md) |
| `yee_layer_characterization/corner3d.jl 8 results` | | with resolution 16: the `options` of `open_yee_plasma.jl` |

All workflows with MPI set `MPIR_CVAR_CH4_PROGRESS_THROTTLE=1` and a count of 0. A
waiting MPICH rank then yields its core after every failed poll. On a 4-core runner
one Allreduce on 8 ranks took 7.6 ms without this throttle and 9.2 µs with it. On 4
ranks it took 0.4 µs either way.

The input `tps_papers` runs the tests of the scripts in `benchmark/tps_papers`: the
Python files `test_*.py` and the Julia files `test_scripts.jl`.

## Physics validation cases

The manual `validation-cases.yml` workflow first tests the tools that the cases share
and loads every case under `validation/`. With `trial` a failing test of the tools fails
its job but not the run. It then runs one group with a job per case. `fluid-wave` runs
cases 18 to 20, 34 and 35, `instability` cases 29 to 33 and `shock` cases 24 to 26.
`wave` runs cases 38, 39 and 36. `reconnection` runs only case 32, `weibel` case 38,
`oblique-damping` case 36 and `kinetic-damping` case 37. `external` builds the pinned
NHDS and Hybrid-VPIC sources for cases 27, 39 and 28, and `external-shock` runs only
case 28. `external-pic` installs the pinned WarpX packages for case 40,
`published-shock` runs only case 25, `open-shock` cases 41 and 45, `resistive-shock` only
case 41, `plane-shock` only case 45, `oblique-shock` cases 42 and 46, `gyrokinetic` only case 43, `annulus` only
case 44 and `relaxation` only case 47. For [case 48](../validation/48_collision_split_order/README.md#running),
`collision-order` runs the five original parts and `hybrid-boris` runs the separate direct
Boris comparison. Both use the same hybrid accuracy limits.
`reactions` runs only case 49 and
`error-control` the seven original profiles of case 50. For that case,
`error-control-icn` runs six continuous-shape profiles with a second
Maxwell correction. `error-control-event` runs the NGP horizon policy
and `error-control-box` runs both independent three-dimensional PCS
comparisons on short periodic axes. Each profile keeps its own gates.
For [case 45](../validation/45_open_hall_shock_plane/README.md#running),
`plane-shock-seeds` gives each of the three seeds its own runner and
checks the combined results in a fourth job.
For [cases 42](../validation/42_preisser2020_oblique_shock/README.md#specific-enthalpy-gradient)
and [46](../validation/46_oblique_shock_mesh/README.md#specific-enthalpy-gradient),
`oblique-enthalpy` passes `--enthalpy` before the artifact options.
Each job compares the same profiles, scalar measurements and convergence
limits as `oblique-shock`. Check both jobs and the individual results
even when the workflow succeeds.
Each job saves its histories, receipts and build logs.

## Devices

[`devices.yml`](../.github/workflows/devices.yml) runs the files in `test/device`.
Its `metal` input selects files for a hosted Mac, which has a virtual Apple GPU.
Its `cuda` input runs all `device/cuda` files on a self-hosted Linux x64
runner labelled `cuda`. A missing device fails the hardware test.
Check the individual job conclusions and the `cuda-device` artifacts.
The [NVIDIA handoff](NVIDIA_HANDOFF.md) describes the same suite on
a standalone PC. Keep the default compiler options for the physical
qualification commands. The [Julia 1.13.6 slab study](../benchmark/measurements/cuda_slab_float32_2026_12_29/README.md#integration-repeats)
passed on both CUDA releases. An earlier CUDA-only compiler failure
on 6.4.1 did not recur throughout a subsequent eight-way option sweep.
Preserve the failing log and record compiler options and package versions
when investigating this failure.

The `CUDA extension load` jobs of the main workflow have no GPU. They check the
parts of the extension that work on the host and execute no device code.
Accelerator acceptance needs a run on the target GPU.

## Acceptance and publication

- Keep every numerical, resource, Aqua and JET gate. Do not raise budgets or
  swallow exit codes to get a green run. The JET report budget is
  `JET_TOTAL_BASELINE` in `test/quality/jet.jl`.
  To reproduce the load order that exposed a path inference problem in
  Tests 8/8, run the following in the resolved test environment from the
  repository root, with normal compiled modules enabled.

  ```
  julia --startup-file=no --threads=1,0 -e 'import HDF5; using HybridPlasmaPIC, Test; include("test/quality/jet.jl")'
  ```

  With Julia 1.13.6, JET 0.13.7 and HDF5 0.17.5, analysis followed a
  generic deserializer into HDF5 even though the MPI readers accept
  paths. The two local reproductions gave 94 external reports. Typing
  the shared serial file reader also covered the torus bootstrap and
  reduced that count to 85 at the same limit of 86. All 27 JET checks
  passed. Four MS-MPI ranks each passed 110 material Yee checks and
  139 solid torus checks including both restart formats.
- Review the source, update the tracker and push each completed change to
  `main`. GitHub starts the automatic workflow.
- Qualify the final published `main` SHA against its full workflow. Read the
  raw job logs.
- Report a billing or runner block only when GitHub's diagnostics show it. It
  never excuses a test failure.
- Record measured costs separately from functional results.

Current status: [package status](OPENCODE_PACKAGE_STATUS.md) ·
[exact-revision audit](DEEP_DEBUG_TRACKER.md#current-progress) ·
[qualification and publication steps](CLAUDE_HANDOFF.md#qualification-and-publication).
