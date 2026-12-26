# Case 32 after the discrete curl change

The [case description](../../../validation/32_magnetic_reconnection/README.md)
gives the physical setup and limits. The recorded revision was
`9c095f90a90a90a45d119f1bec9795ae215c611f`. It includes the Fourier derivative
of the sheet perturbation and predates the [diagnostic optimization](diagnostic_cost.txt).
The latter file describes separate, short comparisons of the old and new FFT
workspaces. The nine production runs here used the original workspace.

## Reproduce the histories and all 79 checks

Start in the current repository root. Use Julia 1.13.5 and Python 3.12 or
later. The recorded Windows environment used an Intel Core Ultra 7 265K,
FFTW.jl 1.10.0, FFTW_jll 3.3.12+0, MPI.jl 0.20.29 and SpectralOperators
0.1.10. These PowerShell commands use an isolated source tree and fresh
artifact directory. No GPU or MPI launcher is needed.

```powershell
$work = Join-Path $env:TEMP ("reconnection-" + [guid]::NewGuid())
$src = Join-Path $work "source"
$out = Join-Path $work "artifacts"
New-Item -ItemType Directory -Path $src | Out-Null
git archive --format=tar --output="$work/source.tar" 9c095f90a90a90a45d119f1bec9795ae215c611f
tar -xf "$work/source.tar" -C $src
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
julia --startup-file=no --project="$src/validation" -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --threads=3 --heap-size-hint=1G --heap-target-increment=512M --gc-sweep-always-full --project="$src/validation" "$src/validation/32_magnetic_reconnection/run.jl" --artifact-dir $out
if ($LASTEXITCODE -ne 0) { throw "Case 32 failed" }
$audit = "benchmark/measurements/reconnection_2026_12_26"
python "$audit/audit_nonlinear.py" $out > "$work/nonlinear.txt"
if ($LASTEXITCODE -ne 0) { throw "Independent reduction failed" }
Compare-Object (Get-Content "$audit/nonlinear.txt") (Get-Content "$work/nonlinear.txt")
```

The commands use the supported case runner, which schedules the nine
profiles over three Julia threads. For the recorded run, three independent
one-thread Julia processes took profiles from the queue `9,7,8,1,2,3,4,5,6`.
Each called `_flux_history(_flux_profiles()[k])` in the same archived
source tree. Julia, FFTW and BLAS each used one thread per process. Each
process saved the profile, complete history and endpoint energies. A final
process checked each profile and cadence, ran the two growth histories and
all decay controls, and used the saved histories in the original case
reduction. Every regenerated history CSV had to match the worker's CSV
byte for byte. This process layout changes elapsed time and memory use.

## Recorded run

All 79 checks passed. On 26 December 2026 the nine workers took 3,633.5 s
of wall time in total with at most three active. The final process took
111.1 s for growth, decay and reduction, overlapping the end of the finest
run. From the first worker launch to the final comparison took 3,683.45 s.
Other CPU jobs were active. These times are observations on this host.

| Profile | Seconds in `_flux_history` | Allocated GB | Peak process MiB |
|---|---:|---:|---:|
| Hyperresistive | 731.8 | 32.388 | 1355 |
| Twice hyperresistive | 726.9 | 32.388 | 1356 |
| Resistive | 752.7 | 32.388 | 1358 |
| Twice resistive | 749.2 | 32.388 | 1356 |
| Inertial | 721.1 | 32.389 | 1356 |
| Other seed | 695.5 | 32.388 | 1357 |
| Double the particles per cell | 1245.0 | 32.470 | 1437 |
| Half the step | 1258.7 | 63.244 | 1358 |
| Finer cells | 3604.8 | 140.536 | 1533 |

The table includes the first compilation within each worker's timed call.
GB counts cumulative allocations in billions of bytes. MiB gives the
process peak from `Sys.maxrss()` through the end of its history and output.

### Repeat with reusable Fourier and interpolation storage

At `f0fb36bc` the same nine problems ran with the same queue and thread
limits. The [worker records and 79 checks](workspace-repeat.txt) include
compilation in each timed call. Every check passed. The independent
decimal reduction produced the identical `nonlinear.txt` file, including
the digests of all nine history CSVs.

| Profile | Seconds in `_flux_history` | Allocated GB | Peak process MiB |
|---|---:|---:|---:|
| Hyperresistive | 620.8 | 1.519 | 1154 |
| Twice hyperresistive | 619.1 | 1.519 | 1222 |
| Resistive | 643.1 | 1.519 | 1154 |
| Twice resistive | 635.2 | 1.519 | 1225 |
| Inertial | 672.9 | 1.519 | 1154 |
| Other seed | 649.6 | 1.519 | 1234 |
| Double the particles per cell | 1164.5 | 1.601 | 1222 |
| Half the step | 1192.8 | 1.524 | 1225 |
| Finer cells | 3155.2 | 1.721 | 1224 |

Cumulative allocations across the nine timed calls fell from 430.58
to 13.96 GB, a 96.8% reduction. The largest process peak fell from
1,533 to 1,234 MiB. The elapsed worker interval fell from 3,633.5 to
3,178.2 seconds. The separate reduction took another 105.6 seconds.
Concurrent workloads differed, so the two elapsed times are descriptive.

### Growth and decay checks

Both growth histories contained 400 samples. Sheet and uniform power
amplifications were 13.04672 and 1.08764, giving a ratio of 11.99549.
For the 24 force-free checks, the largest absolute error subject to the
fixed `1e-8` limit was `1.766e-12`. The two inertial ion velocity errors
were `4.2832e-6` and `1.0718e-6`, below `0.01 dt²` at both step sizes.

The canonical check files and endpoint table had these SHA256 digests.

```text
efa562d6fcde8fe5d9a15a726bb2f5e2332abd1204ead7361b4b07aca56d50a1 32_magnetic_reconnection.csv
e039c015c2ffe26b89921882e8bdc4be7860bb5c30ac8c3236113c19e0f4d5ed 32_magnetic_reconnection_force_free.csv
2cc334b9c72a845c690d1e2a0cf51fb7f8669369755acac815a98fb51e3f0e92 32_magnetic_reconnection_flux.csv
e79a6683aef4bbd58850d9d0e55b1319755b6643e490c23a7e8f471612f90d76 32_magnetic_reconnection_flux_totals.csv
```

## Independent reduction

[The audit](audit_nonlinear.py) uses Python's standard library. It reads the
raw CSVs in decimal arithmetic, verifies the settings and cadence, and
integrates `−η ΔJ_z`, `η_H Δ∇²J_z`, `−d_e² Δ∇²E_z` and `−ΔE_z` separately
using the trapezoidal rule. It checks every recorded partial integral,
repeats the term removals, compares all common times across the repeated
profiles and reconstructs the energy change from the four endpoint
contributions. These inputs are the simulation's fields and energies. This
test independently checks the reduction. A [separate RK4 solver](../../../validation/32_magnetic_reconnection/independent_nonlinear/METHODS.md)
tests the underlying evolution on a smaller mesh.

[The record](nonlinear.txt) gives dimensionless ratios for the three laws,
the omitted term and the energy drift. The first three must each stay at
or below 0.10. The omitted term must give at least 0.20. Energy drift must
stay at or below 0.10 for all eight massless-electron runs. The five repeat
comparisons have limit 0.20. The last column gives the largest absolute
discrepancy between integrated and recorded partial sums. The audit
requires those sums to agree to `2e-12` and the 49 Julia metrics to agree
to `1e-11`. The SHA256 digests identify the exact files from this machine.
Floating-point or FFT differences can change digests on other machines.
