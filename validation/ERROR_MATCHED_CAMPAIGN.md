# Comparing solver cost at matched physical error

Use [`error_matched_campaign.py`](error_matched_campaign.py) to score one
physical problem on one named hardware allocation. All configurations use
the same independent reference, sample grid, uncertainty bounds, observable
tolerances, seeds and repetition count. Compare the measured costs of the
configurations that meet those limits.

## Freeze the campaign

Before taking measurements, record the problem, equations, normalization,
physical duration, geometry, input and initial conditions in the problem
artifact. Record the reference generation commands, source and build identity,
refinement and uncertainty evidence separately. The existing
[reference provenance owner](reference_provenance.jl) supplies source and
artifact receipts for sources such as the independently built case 28.
Case 28 itself uses different initialization and dimensions in the two
codes. Its existing runs need a matched configuration before comparing cost.
[Case 28 scope](28_hybridvpic_perp_shock/README.md)

Name the CPU or accelerator, node type, memory, interconnect, runtime and
driver, process placement, thread affinity, synchronization and sampling
order in the hardware artifact. Each variant supplies the complete Git
revision, a pinned build or dependency receipt, and its exact run
configuration. Use distinct `implementation` names for each release whose
results should be compared separately. One variant represents one fixed set of
solver controls and a fixed rank, thread and device layout.

Create a TOML manifest with the fields below. Replace the quoted digest
placeholders with the lowercase SHA-256 of each actual artifact. Store the
manifest digest in the preregistered campaign record before collecting runs.
This is an example layout, with illustrative tolerances and limits.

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

Repeat `[[variant]]` for each preregistered solver and resolution. The backend
values are `serial`, `threads`, `mpi`, `device` and `mpi-device`. MPI variants
also freeze `mpi_bytes`. Device variants also freeze `device_peak_bytes` and
`host_device_bytes`. Freeze comparable resource budgets across methods within
each comparison.

## Collect runs and reference values

The reference CSV header follows manifest observable order. Each row has a
unique sample ID, a positive quadrature weight and one nominal value and
nonnegative absolute uncertainty bound per observable. Freeze the sample IDs
for the same space and time locations for every method. For example:

```csv
sample,weight,B_real,B_real_uncertainty,B_imag,B_imag_uncertainty
time001,1,0.1,0.00001,-0.03,0.00001
```

An observation CSV has the same sample IDs in reference order and only the
observable columns, here `sample,B_real,B_imag`. For a wave campaign, use
the actual complex histories at the frozen evaluation times, with an
independent exact or converged reference. Preserve the unprojected histories,
commands and build records. The [production parallel-wave case](34_production_parallel_dispersion/README.md)
documents the represented mode and the reference equations.

Collect every seed and repetition at
`runs/VARIANT/SEED-REPEAT/receipt.toml`, with repetitions numbered from one.
Log and observation paths are relative to that trial directory. Run the
variants in the declared interleaved order under the allocation. Preserve
startup and cold compile costs separately from setup and synchronized solve.
Record disjoint nanosecond segments inside the full launch-to-result wall
time. A prebuilt binary can have zero runtime compile time. Retain its
build identity and elapsed build time in the pinned build record.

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

On MPI use the slowest rank for the synchronized steady phase, count
inter-rank payload bytes sent once, and record peak host bytes across the
allocation under the declared measurement method. On a device, synchronize
before ending the steady phase and include host/device transfer bytes in both
directions. Retain per-rank and per-device measurements in the log. A failed
attempt uses `status = "failed"`, its verified log and a `reason`. Omit
`observations` and `measurement` for failed trials.

## Score the campaign

```sh
python3 validation/error_matched_campaign.py /path/to/campaign.toml \\
  --sha256 "$PREREGISTERED_CAMPAIGN_SHA256" > campaign-report.json
```

Python 3.11 or later runs the scorer with the standard library. It uses
`abs(candidate - reference) + uncertainty` for each sample and then the
declared weighted RMS or maximum norm. It compares exact squared bounds
over the parsed binary64 observations and displays rounded error ratios.
Every required trial of a variant must meet all accuracy and resource limits.
Missing runs, recorded failures and out-of-budget measurements appear in the
JSON. Within each implementation and layout, the report identifies the
eligible variant with the lowest observed median full wall time. That ranking
describes the supplied samples. Replicate uncertainty and scaling over actual
machine sizes require their own measurements.

The exit status is `0` when every receipt is present and each resource group
has an eligible variant, `2` when either coverage gate is open, and `1` for
invalid input or evidence. A digest binds an artifact to the supplied record.
Review the pinned campaign and its raw evidence to accept physical equivalence,
independence and whether costs were collected as specified.
