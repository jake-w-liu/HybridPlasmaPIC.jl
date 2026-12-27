# Comparing solver cost at matched physical error

[`error_matched_campaign.py`](error_matched_campaign.py) scores one physical
problem on one named hardware allocation. Every configuration ("variant") is
held to the same independent reference, sample grid, uncertainty bounds,
observable tolerances, seeds and repetition count. The scorer then reports the
measured cost of the variants that meet those limits.

## Freeze the campaign

Before measuring, write four artifacts and pin each one by its lowercase
SHA-256 digest in the campaign manifest:

- **problem**: equations, normalization, physical duration, geometry, inputs
  and initial conditions.
- **hardware**: CPU or accelerator, node type, memory, interconnect, runtime
  and driver, process placement, thread affinity, synchronization and sampling
  order.
- **reference**: the reference CSV (format below).
- **reference_evidence**: how the reference was generated, with source and
  build identity, refinement and uncertainty evidence.
  [`reference_provenance.jl`](reference_provenance.jl) records source and
  artifact receipts for external codes.

Each variant is one fixed set of solver controls on one fixed rank, thread and
device layout. It names a full 40- or 64-hex Git revision and pins its run
configuration and build record. Give each release that should be ranked
separately its own `implementation` name.

Example manifest (tolerances and limits are illustrative):

```toml
schema = 1
id = "cold-parallel-whistler"
seeds = [4, 8, 12]
repeats = 3
problem = { path = "problem.toml", sha256 = "PROBLEM_DIGEST" }
hardware = { path = "hardware.toml", sha256 = "HARDWARE_DIGEST" }
reference = { path = "reference.csv", sha256 = "REFERENCE_DIGEST" }
reference_evidence = { path = "reference.txt", sha256 = "REFERENCE_EVIDENCE_DIGEST" }

[observable.B_real]
norm = "rms"
max_error = 0.000001

[observable.B_imag]
norm = "maximum"
max_error = 0.000002

[[variant]]
id = "cpu-solver-dt01"
implementation = "cpu-solver"
revision = "FULL_GIT_REVISION"
backend = "serial"
nodes = 1
ranks = 1
threads_per_rank = 1
devices = 0
configuration = { path = "configs/dt01.toml", sha256 = "CONFIG_DIGEST" }
build = { path = "build/solver.toml", sha256 = "BUILD_DIGEST" }
limits = { wall_ns = 60000000000, host_peak_bytes = 4294967296 }
```

Repeat `[[variant]]` for each solver and resolution. Rules the scorer enforces:

- All artifact paths are relative, stay inside the manifest's directory, are
  nonempty and match their digests.
- `backend` is `serial`, `threads`, `mpi`, `device` or `mpi-device`. Only MPI
  backends may use more than one rank; `serial` uses one thread; device
  backends need `devices > 0` and the others `devices = 0`; `nodes <= ranks`.
- `limits` lists exactly the applicable budgets: `wall_ns` and
  `host_peak_bytes`, plus `mpi_bytes` for MPI backends and
  `device_peak_bytes` and `host_device_bytes` for device backends.
- `norm` is `rms` or `maximum`; `max_error` is positive.

Record the manifest digest in the preregistered campaign record before
collecting runs. Use comparable resource budgets across the methods being
compared.

## Collect runs and reference values

The reference CSV columns follow the manifest's observable order. Each row has
a unique sample ID, a positive quadrature weight, and per observable a nominal
value and a nonnegative absolute uncertainty bound:

```csv
sample,weight,B_real,B_real_uncertainty,B_imag,B_imag_uncertainty
time001,1,0.1,0.00001,-0.03,0.00001
```

An observation CSV has the same sample IDs in the same order and only the
observable columns, here `sample,B_real,B_imag`. Sample IDs refer to the same
space and time locations for every method.

[Case 34](34_production_parallel_dispersion/README.md) provides an adapter,
`campaign_trial.jl`, that writes the reference and observation CSVs for a cold
whistler or ion-cyclotron wave and compares the production Hall and hybrid CPU
solvers at the same physical sample times.

Each seed and repetition has a receipt at
`runs/VARIANT/SEED-REPEAT/receipt.toml`, with repetitions numbered from one.
Log and observation paths are relative to that trial directory.

```toml
schema = 1
campaign_sha256 = "PREREGISTERED_CAMPAIGN_DIGEST"
variant = "cpu-solver-dt01"
seed = 4
repeat = 1
status = "ok"
log = { path = "process.log", sha256 = "LOG_DIGEST" }
observations = { path = "observations.csv", sha256 = "OBSERVATIONS_DIGEST" }

[measurement]
wall_ns = 428000000
compile_ns = 140000000
setup_ns = 42000000
steady_ns = 231000000
host_peak_bytes = 70254592
```

`measurement` lists exactly the five base fields plus the backend's extra
budget fields. `wall_ns` is the full launch-to-result time; `compile_ns`,
`setup_ns` and `steady_ns` are disjoint segments and must not sum past it. A
prebuilt binary can report zero compile time; keep its build time in the
build record.

Measurement conventions (not checked by the scorer):

- Interleave variants rather than running each in a block.
- MPI: time the steady phase on the slowest rank, count inter-rank payload
  bytes once, and record peak host bytes across the allocation.
- Device: synchronize before ending the steady phase, and count host/device
  transfer bytes in both directions.
- Keep per-rank and per-device measurements in the log.

A failed attempt has `status = "failed"`, its log and a nonempty `reason`, and
no `observations` or `measurement`.

## Score the campaign

```sh
python3 validation/error_matched_campaign.py /path/to/campaign.toml \
  --sha256 "$PREREGISTERED_CAMPAIGN_SHA256" > campaign-report.json
```

The scorer needs Python 3.11 or later and only the standard library. For each
sample it takes `abs(candidate - reference) + uncertainty`, then applies the
observable's weighted RMS (weights normalized by their sum) or maximum norm.
Pass/fail compares exact squared values of the parsed binary64 data; the
reported errors and limit fractions are rounded.

Each trial is `eligible`, `outside_limits` (accuracy or resource budget
exceeded), `failed` or `missing`. A variant is eligible only when every
required trial is eligible. Within each resource group (implementation,
backend and layout) the report names the eligible variant with the lowest
median `wall_ns`, breaking ties by variant ID. This ranks the supplied samples
only; replicate uncertainty and scaling across machine sizes need their own
measurements.

Exit status is `0` when every receipt is present and every resource group has
an eligible variant, `2` when either condition fails, and `1` for invalid input
or evidence. Digests bind artifacts to the record; reviewers still have to
check the pinned campaign and raw evidence for physical equivalence, reference
independence and correct cost collection.

## Serial cold waves

At [`4c76cca1`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51878254360)
both solvers met the target at 32 cells. At 16 cells the hybrid solver missed
it on both waves. Each campaign froze a continuum eigenvector of amplitude
10⁻⁴, mode 1 on a periodic length 2π, and sampled the complex magnetic
amplitude every 1/16 through time 2. The real and imaginary components each
had an absolute limit of 2 × 10⁻⁶ including reference uncertainty of 10⁻¹⁸.
The 256-bit and 512-bit reference traces rounded to identical files.

Run [the campaign](../benchmark/matched_parallel_wave.jl) once per branch
with `scripts=["matched_parallel_wave.jl whistler","matched_parallel_wave.jl ioncyclotron"]`
in the benchmark workflow. The step is 1/(8 × cells). Hybrid uses 16 markers
per cell and eight field subcycles. Both solvers use a deterministic start,
one Julia 1.13.5 thread and one BLAS thread. The driver prints the campaign
digest before launching three fresh processes per configuration in rotating
order. Each process has a 300-second and 4 GiB budget.

| Branch | Solver and cells | Largest component error | Eligible | Wall (s) | Setup (ms) | Evolution (ms) | Peak (MB) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| Whistler | Hall 16 | 6.86e-14 | yes | 7.773 | 1.414 | 2.687 | 714.6 |
| Whistler | Hybrid 16 | 4.07e-6 | no | 9.012 | 1.593 | 22.045 | 740.7 |
| Whistler | Hall 32 | 4.29e-15 | yes | 7.693 | 1.902 | 7.524 | 711.3 |
| Whistler | Hybrid 32 | 1.03e-6 | yes | 9.146 | 2.121 | 77.559 | 740.4 |
| Ion cyclotron | Hall 16 | 5.29e-16 | yes | 9.637 | 1.600 | 3.333 | 710.1 |
| Ion cyclotron | Hybrid 16 | 2.98e-6 | no | 11.286 | 1.772 | 31.584 | 740.2 |
| Ion cyclotron | Hall 32 | 3.41e-17 | yes | 9.675 | 2.282 | 9.443 | 711.6 |
| Ion cyclotron | Hybrid 32 | 7.49e-7 | yes | 11.351 | 2.387 | 120.786 | 743.6 |

Times are medians. Wall time includes startup, compilation and output.
Setup and evolution exclude measured compilation. Peak resident memory
is the largest of the repeats, rounded up in decimal MB. Compare within a
branch only. The [whistler job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51878254360/job/160391271692)
ran on Granite Rapids and the [ion-cyclotron job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51878254360/job/160391272056)
on Emerald Rapids. These small waves do not establish scaling, a general
solver ranking or a result for noisy, distributed or device workloads.

The SHA-256 pins for `campaign.toml` are
`7484b4f260a2238b80ad9c9731534b40aeba86c7b8fe1309f6903a62a1f9de8e`
for `results-0/parallel-whistler` and
`6c75dd8e6b12958ead1f179b18d7babd595aa4106747e297c0344c2623e827f1`
for `results-1/parallel-ioncyclotron`. Each artifact includes the rejected
trials, raw observations, resolved project, manifest and scorer report.

## Serial and NVIDIA cold waves

[The single-device driver](../benchmark/matched_cuda_wave.jl) extends
the serial Case 34 comparison to resident CUDA hybrid PIC. It reuses
the continuum eigenvector, 256- and 512-bit reference check, sample
times, tolerances, launch budget and three fresh processes per
configuration. The host process and each worker use a single Julia
thread. Use a clean checkout with a separate Julia project containing
that checkout as a developed package, CUDA, FFTW and MPI. The command
requires a new directory and a working NVIDIA device and cuFFT.

```sh
julia --startup-file=no -t1 --project=ENV benchmark/matched_cuda_wave.jl DIR whistler ioncyclotron
```

Each branch has 18 trials. Both meshes have 16 particles per cell
and eight magnetic subcycles. The [CUDA worker](../benchmark/matched_cuda_wave_observe.jl)
records every CUPTI copy during setup and advance, including the
downloads of density and two field components at the 33 sample times.
The worker checks for dropped records. It reports both device pool
high water marks, with the reserved value counted against the 1 GiB
budget. This excludes allocations outside the pool. The host-device
budget is 16 MiB for the entire trial. The optional
`HPIC_MIN_FREE_BYTES` waits for free host memory between launches.
It does not change any timed phase or limit.

Both manifests and their digests are written before the first trial.
The driver invokes the same Python scorer after each branch, preserving
all receipts and failing the command on any failed run or unrepresented
resource group. On Windows use Python 3.11 or later as `python`.

The [Windows comparison at `b63d5be8`](../benchmark/measurements/cuda_matched_2026_12_27/README.md)
retains all 36 receipts and both pinned campaigns. At 16 cells every
configuration missed the magnetic threshold. At 32 cells all three
implementations passed on each wave. The largest error upper bounds
at 32 cells were below 1.027 × 10⁻⁶ for the whistler and
7.490 × 10⁻⁷ for the ion cyclotron wave. All resource limits held.

Median launch-to-result times for the 32-cell whistler were 11.953 s
on one CPU thread, 47.511 s on CUDA Float32 and 52.279 s on CUDA
Float64. The corresponding ion cyclotron times were 11.815, 47.652
and 57.709 s. This comparison covers only 512 markers at the
qualifying resolution. The measurements include compilation,
sampling, file output and the CUDA transfer trace. Larger meshes
and rank or device scaling require separate campaigns.
