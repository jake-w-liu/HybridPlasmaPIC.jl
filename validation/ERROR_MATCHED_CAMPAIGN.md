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
