# Defect tracker

This file lists the defects confirmed by the deep-debug audits. Open defects
have an owner and the work that remains. Closed defects are listed with the
commit that fixed them. Git history holds the full evidence for each finding.

Missing physics, backends and scaling work are capability gaps, not defects.
The [support matrix](OPENCODE_SUPPORT_MATRIX.md) and the
[package status](OPENCODE_PACKAGE_STATUS.md) track those.

A finding gets an ID (`AREA-NNN`) only after a reproducing witness confirms
it. That witness can be a failing test, an independent oracle or a standalone
probe. A defect is closed when its fix is on `main`.

## Numerical accuracy standard

The numerical contract is normwise. For finite inputs, each operation keeps
its documented range and nearest-overflow behaviour. Where native arithmetic
cannot be certified, it falls back to exact or bounded wider replay.
Cancellation is judged at the scale of the operation, not by relative error on
a component that is nearly zero. A certificate may keep the native result only
under its documented range and arithmetic premises. Each model guide owns its
own equations, centering and method-specific limits.

## Current progress

- Implementation and qualification status: [package status](OPENCODE_PACKAGE_STATUS.md).
- Model scopes and unsupported combinations: [support matrix](OPENCODE_SUPPORT_MATRIX.md).
- Hosted CI jobs and how a revision is qualified: [CI](CI.md).
- Continuation notes: [handoff](CLAUDE_HANDOFF.md).

## Completeness roadmap

The [support matrix](OPENCODE_SUPPORT_MATRIX.md) tracks the remaining
capability work and the [package status](OPENCODE_PACKAGE_STATUS.md) tracks
its order. This tracker does not.

## Open defects

| ID | Area | Symptom | Owner | Status |
| --- | --- | --- | --- | --- |
| CI-013 | [8df40800 group 11](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/48827549266/job/150132808827) | Julia 1.12 reported 42 package locations and 193 total, including missing ion wall receipts, solid torus vector construction and tuple scaling in the scalar Hodge kernel. | Boundary, mesh and Maxwell owners | Validate wall history before reuse, constrain constructor inputs and select Hodge scales inside the scalar method. Applied the [hosted formatter patch for 51b4f3c5](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/48972742402) before the code fixes. Keep the JET limit at 86 and check both Julia versions. |
| CI-012 | [13fb5d9b](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/48821086495) and [39a9107a](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/48821974143) | Each had 40 passes and seven failures. JET reported 36 package locations and 169/153 total. Both runs predate the MPI and fixed-source fixes. Formatting also failed. | Open Hall, Cartesian AMR and CI | Separate face heat and conductance bindings, check finite donor energy, restrict centered heat to supported conduction and require typed ghost sources. Keep the newest pending automatic run per ref. Recheck all 47 jobs on the published revision. |
| CI-011 | [Julia 1.12](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/48819560829/job/150104399840) and [latest](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/48819560829/job/150104399774) at `40b0b228` | 23 package reports and 151/135 total. JET flagged the captured seed in the tangential wall sampler. | Bounded Yee plates | Moved seed mixing outside the closure scope with the same key order and applied the new formatter changes. This run also predates the MPI and fixed-source repairs. Hosted confirmation pending. |
| CI-010 | [Hosted run at 7d7f8fa2](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/48819108558) | 40 passes, seven failures. Both Julia lanes reported the same MPI record, fixed population message and JET counts as CI-009. The formatter also changed the field-aligned workspace. | Inference and formatting | Applied the additional hosted patch and narrowed the validated NGP calendar before copying its rows. The run predates `d28d1fad` and `84d677f6`. Confirmation on current `main` remains pending. |
| CI-009 | [Julia 1.12](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/48818926822/job/150102138667) and [latest](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/48818926822/job/150102137733) at `0ba9aa27` | 22 package reports, 150/134 total. Three additional reports cover optional neutral inventory, missing stream stock and a captured meridian polynomial. | Ionizing electrostatics and annular walls | `84d677f6` separates the polynomial bindings and checks optional values. Applied matching [hosted formatter](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/48818926822/job/150102137140) edits in 11 files. This run predates CI-006 and CI-008 repairs. Both group 11 lanes and formatting need fresh results. |
| CI-008 | [Open Hall inference at f660449e](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/48818156481/job/150099397230) | Julia 1.12 and latest reported 19 package findings and 143/127 total before CI-006 repairs. The report includes mixed conduction histories, donor heat entering a centered operator and a missing planar result. | Open Hall | Added explicit stage and history checks. Both Julia lanes still need zero package reports and at most 86 total. |
| CI-007 | [Whistler allocation](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/48816933192/job/150095934248) | Latest Julia group 1 reported a 768-byte difference on the first 128-mode Float16 CN sample with one step. The limit is 512 bytes. | `src/integrators/semi_implicit.jl` | Normalize the counter before entering one shared packet specialization. Cause and effect on allocation remain unverified. Repeat group 1 on both supported Julia lanes with the original allocation gate. |
| CI-006 | [Hosted run at 7a30cb95](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/48817128101) | Two-rank ES rejected a named configuration. Group 16 failed three fixed EMPIC diagnostic assertions. Group 11 reported 17 package locations and 137/121 total JET findings. Formatting also failed. | MPI agreement, collision and model maintainers | Configuration decoding, diagnostics and inference paths revised. Applied matching formatter changes from this run and [693b1a5a](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/48817220788). Later edits still require a fresh formatter result. Rerun both Julia lanes, MPI, formatting and group 14 (runner disconnected). Gates unchanged. |
| NUM-001 | BigFloat runtime | When several threads call BigFloat transcendental functions (`exp`, `log`, π) at once, the stock Julia 1.12 and 1.13 runtimes can return wrong values. The cause is the shared constant caches in MPFR 4.2.2. | [MPFR upstream report](../handoff/history/MPFR_UPSTREAM_REPORT.md) | Open upstream. The standalone C reproducer and the prepared report cover the shared cache. On `main`, `BigFloat` radiation attenuation uses an integer enclosure in `src/particles/radiation_reaction.jl`. Directed-rounding and multithreaded qualification remain pending. |
| PIC-005 | EMPIC continuity | Density subtraction, FFT materialization and residual arithmetic lose finite results near the floating-point range limits, in both the continuity diagnostic and the current correction. | [EMPIC species](EMPIC_SPECIES_IMPLEMENTATION.md); `_empic_correct_current!` in `src/models/full_pic.jl` | The diagnostic range repair (`1214234`) and bounded general recovery (`a15774cf`) are on main. Planar recovery, guarded Poisson and Gauss transforms, and a bounded inverse for wide spectral denominators are on `main`. Coupled schemas 5 and 7 use the extended range guards, while 4 and 6 retain the ordinary spectral policy. Severe FFT cancellation on arbitrary grids and targeted runtime coverage remain open. |
| ENERGY-004 | Energy diagnostics | Finite reservoirs whose exact sum is finite gave a NaN, infinite or zero `energy_budget` total. | [Evolving electrons](EVOLVING_ELECTRONS.md); `energy_budget` in `src/diagnostics/conservation.jl` | Component repairs are on `main`: kinetic `850fe46`, field `5df5c38`, CGL `63f2420` and inertia `ffdb522`. The source certifies the complete total before it keeps the ordinary sum. Open: resource acceptance, meaning unchanged ordinary allocations and a paired median latency ratio of at most 1.5. |

### Uniform background in periodic Poisson solves

On a four-cell grid with density `[1, 2, 1, 0]` and background `2^80`,
each old Float64 subtraction rounds to the same value. The periodic Poisson
solve then sees only DC even though the density contains the fundamental
mode. The implementation keeps the native subtraction when it is exact and
otherwise chooses an exact shift before the transform. Qualification should
exercise both public scalar Poisson entry points and compare the fundamental
electric field with `[1, 0, -1, 0] / k₁`.

### Represented clock follow-up

The shared step preflight now rejects a positive interval that rounds to an
unchanged clock, before a particle or field update. Each fast EMPIC interval
must advance under the same sequential rounding used for restart. The scalar
MPI reference step reports local preflight rejection to peers before the
first deposition reduction. Runtime checks remain pending for
`time = 1.0, dt = eps(1.0)/4`, a fast step that crosses a power of two before
a subsequent interval stalls, and a one-rank preflight failure.

### Checkpoint migration follow-up

Source comparison with published `454b7df2` shows that `c3994702` removed
accepted legacy readers for EMPIC collections, adaptive open Yee EMPIC,
implicit Yee EMPIC, CUDA hybrid, MPI/CUDA electrostatics and Metal hybrid.
`f889ef28` restored these readers and is an ancestor of `main`. Qualification needs
matching legacy fixtures at the raw and archive entry points where applicable,
a changed-layout fixture for CUDA MPI, and rejection of incompatible or
malformed envelopes. See the [support matrix](OPENCODE_SUPPORT_MATRIX.md).

## Closed defects

| Area | IDs and fix commits | Resolution |
| --- | --- | --- |
| Time stepping and restart | TIME-001 `def6548` `66ae6f3`, TIME-002 `236d5d9`, TIME-003 `f437600`, CFL-001 `27b4c8d`, SUBCYCLE-001 `c5fef77`, RESTART-001 `1138317`, RESTART-002 `b200c76`, RESTART-003 `9856971`, RESTART-004 `5c47d75`, RESTART-005 `ecb8c86` | Correct half-step and kick intervals after `dt` changes. No clock overflow and no step-counter wrap. Timestep recommendations keep their range. General EMPIC has electron subcycling. CAM-CL, ES, EM, Hall-MHD and multispecies hybrid all have checkpoint and archive support. |
| Checkpoint and I/O | IO-001 `d1db13d`, IO-002 `236d5d9`, IO-003 `c7b1c6f`, IO-004 `b228b3f`, IO-005 `236d5d9`, IO-006 `9397d9b`, IO-007 `5af7a73`, IO-008 `ba7da29`, IO-009, IO-010 `876baf7`, IO-011 `fe519e9`, MPI-001 `230fd58`, MPI-002 `aba03a9` | `save_run` reads back its own output. Restore rejects changed model parameters, aliased or overlapping storage, detached configuration links and invalid clocks. Field reads are bounded and HDF5 handles strided views. A failed serial or MPI save leaves the previous checkpoint intact, and a validation failure on one rank restores no rank. |
| Particle storage and moments | PERF-001 `58fa769`, MOM-001 `d2c3da7`, GROWTH-001 `16c9776`, GROWTH-002 `7c6e1e4`, MOMENT-001 `240f77c`, MOMENT-002 `4cd642c`, MOMENT-003 `6ad7276`, THR-007 `240f77c` | Vector gather evaluates the stencil once. Particle weights are no longer used as scratch. Append and migration reject non-resizable or aliased storage and publish nothing on failure. Per-species and combined charge and current moments keep their finite values. Threaded deposition rejects aliased outputs. |
| Multispecies hybrid | MSPEC-001 `b57d11e`, MSPEC-002 `67f01b7`, MSPEC-003 `ac88424` | Hybrid, CAM-CL and MPI steppers evolve ordered ion collections. Collection energy and momentum budgets handle empty populations. |
| ES/EM PIC fields | PIC-001 `43b6587`, PIC-002 `0f53361`, PIC-003 `8e7d5be`, PIC-004 `4f4fec4`, PIC-006 `b73abfe`, PIC-007 `7b50b51`, VALID-001 `e9c4fa7` | The continuity diagnostic reports changes in total charge. Maxwell curl, Poisson/Gauss projection and the legacy Nyquist and longitudinal current paths keep representable results. Validation case 20 meets its charge-residual tolerance. |
| Energy and closures | ENERGY-001 `bef9802`, ENERGY-002 `240f77c`, ENERGY-003 `2330379`, ENERGY-005 `5df5c38`, ENERGY-006 `6e7fb01`, ENERGY-007 `7104c61`, ENERGY-008 `daea194`, ENERGY-009 `dd539da`, ENERGY-010 `5c2796b`, CLOSURE-001 `0d8c8e8`, CLOSURE-002 `15662e1` | EM, relativistic, isothermal, polytropic, magnetic and shock-flux energies keep finite complete values. True overflow is reported rather than hidden. The energy documentation no longer equates the Ohmic quadratic form with total loss. Polytropic pressure is accurate, and the pressure path rejects union element types. |
| Hall-MHD | HALL-001 `f1f946e`, HALL-002 `d950dde`, HALL-003 `f96502c`, PERF-002 `870b544` | The final projection and Ohm evaluation no longer throw. Density exactly at the floor is accepted, and infinite electric fields are rejected. Forward transforms are reused across gradient axes. |
| Guiding centre | GYRO-001 `2eeecd6`, GYRO-002 `e9991e9`, GYRO-003 `109fe7a`, GYRO-004 `3dd9f24`, GYRO-005 `de6151d`, PERF-003 `bc7e209` | Drift, parallel velocity, position, public drift helpers and ring averages keep finite results. Ordinary ring points avoid repeated expansion work. |
| AMR | AMR-001 `d23dec5`, AMR-002 `06b637a`, AMR-003 `c083043`, AMR-004 `ffb23ae`, AMR-005 `e5b082a` | Affine profiles stay exact, and cell centres, reconstructed children, restriction and output conversion keep their precision. |
| Radiation and relativity | RR-001 `fdca823`, RR-002 `6d9b0b74`, RR-003 `6d9b0b74`, REL-001 `43881de` | Radiation inputs are validated after conversion. For `Float16`, `Float32` and `Float64` particles, drag scales the velocity by a factor in [0, 1], so it stays finite and never heats. Concurrent `BigFloat` use is tracked under NUM-001. Superluminal stored components are rejected. |
| Other models and MPI | KDV-002 `c5d7e94`, RAY-001 `6a6b316`, COLL-001 `b251cb7`, PERF-004 `0f5b205`, PERF-005 `afc324f`, PERF-006 `b3e2eb6` | The KdV filter removes excluded-input and cutoff aliases. Ray-tracing magnetic derivatives are stable. Ionization stays accurate at floating-point boundaries. FFT plans, dyadic digit extraction and rank classification avoid repeated allocation. |
| CI, tests and packaging | PKG-001 `4b5611d`, CI-001 `68b854d`, CI-002, CI-003 `240f77c`, CI-004 `240f77c`, CI-005 `4c03c87`, FORMAT-001 `cf53bc4`, JET-001 `c76e39c`, JET-002 `6341c4b`, TEST-001 `44f749f`, TEST-002 `15662e1`, TEST-003 `15662e1` | CI runs Julia 1.12 and the latest stable release. Aqua import errors fail the job, and new pushes no longer cancel checks on earlier commits. The 8-rank job fits its time limit, and the MPI publication fixture no longer races. Test fixtures are fully initialized, and the prior JET baseline passed. See CI-006 for the subsequent regression. |

## Verification commands

- Hosted CI: `gh workflow run HybridPlasmaPIC-CI.yml --ref <branch>`. It runs
  the package suite on Julia 1.12 and `1` (latest stable). See [CI](CI.md).
- MPI: CI runs `tools/ci_mpi_smoke.jl core` and `tools/ci_mpi_smoke.jl pressure`
  at 2, 4 and 8 ranks (`MPI_RANKS`). `core` wraps `test/test_mpi_multirank.jl
  --core-only`, and `pressure` runs `test/test_evolving_pressure_mpi.jl`.
  Separate physical-pencil jobs run `tools/ci_distributed_fft.jl`.
- Coupling: `julia --project=. test/test_deposit.jl`.
- Kernel timing and allocation: `julia --project=. benchmark/benchmarks.jl`.
- Validation: `julia --project=validation validation/run_validation.jl --quick`.
- Before committing: `git diff --check`, and format with JuliaFormatter
  using `.JuliaFormatter.toml`.
