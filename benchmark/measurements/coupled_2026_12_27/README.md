# Coupled EMPIC on the December workstation

The [Case 50 study](../../../validation/50_coupled_error_control/README.md)
passed 116 of 120 checks. Four of the original seven step fits still
fall outside 2 ± 0.25. The additional policies and box profiles use
the original step sizes, tolerances, norms and limits. They have
separate names and results.

| Profiles | Passed | Total | Missed step orders |
| --- | ---: | ---: | --- |
| Original line, plane and nearest-node runs | 48 | 52 | Plane CIC 2.360, TSC 2.328, PCS 2.278 and line NGP 1.670 |
| Additional Maxwell correction on the line and plane | 48 | 48 | — |
| NGP with horizon recovery | 4 | 4 | — |
| 4 × 3 × 3 PCS with the two field updates | 16 | 16 | — |

## Data and independent checks

The tab-separated files preserve the values in the Julia output.

- [Decisions](metrics.tsv) include every failure. [Endpoint sweeps](sweeps.tsv)
  contain all 160 errors. The earlier 14 profiles reproduced all 140
  errors from before the reference change.
- [Local errors](intervals.tsv) include 1,895 accepted intervals. The
  estimator and branch errors use the controller tolerance as their
  unit. The crossing column counts changes of spline cell between the
  initial, accepted and Euler endpoints.
- The [cell check](cells.tsv) sampled the reference trajectory at each
  of the 32 RK4 substep endpoints in every interval. The same 301
  intervals showed a change of cell under both tests. An exit and
  return between samples could still escape detection.
- [Image sums](images.tsv) cover 19 grids with each of CIC, TSC and PCS.
  For each grid and shape, 67 markers included nodes, half-cell shifts
  and positions outside the box. The maximum absolute row sum error was below
  8.89 × 10⁻¹⁶. Multiplying the reference matrix by a random field agreed
  with `gather_scalar!` within 1.45 × 10⁻¹⁵. Multiplying its transpose
  by random weights agreed with `deposit_scalar!` within 1.36 × 10⁻¹³.
  These checks used `Xoshiro(1027)` with the grids in file order.
- [Continuations](replay.tsv) compare both the arrays and decoded state
  after another 1/2 time unit in a fresh Julia process. All 32 restored
  runs matched. In the separate 14-profile and two-profile runs recorded
  here, six serialized files also matched byte for byte. The [combined
  repeat](replay_repeat.tsv) reproduced all 32 states and seven encodings.
- [Closest image only](nearest.tsv) preserves both rejected box sweeps.
  The Case 50 reference at `7da6b5fc` dropped one or more periodic images
  on short axes. The error approached 0.00170 for both pairs. The ratios of the
  change under reference refinement to the smallest measured error
  were 1.6241 × 10⁻⁸ and 1.6250 × 10⁻⁸. Refining time in the reference
  left its spatial error in place.
- [Transfers](transfers.tsv) and [flight durations](flights.tsv) come
  from the [vacuum and plasma comparison](../../coupled_convergence.jl).
  Each of the 50 measured endpoint errors agrees with the corresponding
  Case 50 sweep value. The largest absolute difference between the
  measured and predicted complex vacuum amplitude ratios was 5.73 × 10⁻¹⁴.

A separate Python reduction checked the 120 decisions against their
limits and recomputed all 32 log-log fits and all 56 local error and
effectivity metrics. It also computed each vacuum amplitude by multiplying
the one-step polynomials on the 2,592 recorded flights. This checks the
reduction of the measurements. The independent temporal reference is
the dense Fourier and RK4 calculation in Case 50.

## Why the step fits depend on the field update and event times

For the plane at 1/16, the maximum retained angular frequency is
25.2198567. The vacuum amplitude grows by 41.8352 under eight Heun
steps. A second Maxwell correction gives a gain of 0.02975. Both
predictions use the actual accepted times. The table shows how much
of the squared endpoint error lies in the transverse fields on the
outermost Fourier shell, computed as `(transverse / error)^2`.

| Plane shape | Heun error | Shell share | Additional correction error | Shell share |
| --- | ---: | ---: | ---: | ---: |
| CIC | 0.185851 | 71.5% | 0.020786 | 7.1% |
| TSC | 0.128153 | 64.6% | 0.016362 | 3.1% |
| PCS | 0.089237 | 56.0% | 0.013975 | 1.6% |

For the line, 13 NGP crossings occurred in every step sweep. A crossing
cuts a flight short, which also limits how far the following flights
can grow. Write `W = sum(dt^3) / sum(dt)` for the accumulated cubic
weights of the local truncation errors per unit time. Equal steps of
length `h` give `W = h^2`. On the original sequence `W/h^2` rose from
0.290 to 0.950 between the coarsest and finest proposed steps.

| Flight sequence | Exponent of W | Vacuum error exponent | Plasma error exponent |
| --- | ---: | ---: | ---: |
| Uniform | 2 | 2.221 | — |
| NGP | 1.623 | 1.658 | 1.670 |
| NGP with horizon recovery | 1.824 | 1.927 | 1.891 |

Every exponent uses the same five proposed steps. Replaying the
accepted widths in vacuum isolates the effect of timing. Horizon
recovery increased the coarse plasma error from 0.00619 to 0.01363.
Its higher fitted order alone gives no advantage at matched error.

## Reference and diagnostic costs

The convergence diagnostic applied `compile=min` to the module containing
the dense RK4 reference. The new version limits that setting to the driver
that inspects nested histories. A preliminary comparison of 32 warm RK4
steps allocated 169.60 MB with the earlier setting. Putting the reference
inside a child module still allocated 209.34 MB. Moving just the driver
into a child module allocated 10.66 MB. All three computations
returned the same squared electric field norm.

The complete `box_pcs` comparison used fresh Julia processes and the
solver at `7da6b5fc`. In both variants the benchmark included the
three-dimensional vacuum wave. For the earlier compiler setting, keep
the directive in `CoupledConvergence` and omit the nested `Driver` module
and its imports. Each timing used `@timed include(...)` after loading
HybridPlasmaPIC, FFTW and LinearAlgebra. It includes compilation, model
setup, the 4,096-step reference, all five coupled and vacuum trajectories,
diagnostics and both CSV writes.

The [timings and memory data](costs.tsv) include two pairs of runs.
The initial image sum looped over the images inside the spline.
The final version first reduces the position modulo the period and
bounds the loop. Each row lists the original compiler scope first
and then the driver scope, regardless of execution order.

| Image sum and execution order | Elapsed seconds | Allocated GB | Peak resident GB |
| --- | ---: | ---: | ---: |
| Initial, module first | 284.38 → 50.29 | 31.25 → 11.47 | 1.37 → 1.42 |
| Bounded, driver first | 310.45 → 47.57 | 32.65 → 11.47 | 1.33 → 1.52 |

Both CSV files were byte-identical across all four processes. Limiting
`compile=min` to the driver reduced time and cumulative allocation in
both runs. Peak resident memory increased in both runs.

The ten-profile diagnostic using the updated reference took 226.14 s
and allocated 77.91 GB with a process peak of 3.58 GB. All 20 CSV files
matched those of the earlier run with the image sum before the winding
check. The numerical checks and compiler settings concern this diagnostic.
The production time integrator is unchanged.

The combined 16-profile validation with the bounded image sum took
732.62 s, including the fresh process for continuation. The parent
allocated 206.15 GB cumulatively and reached 5.94 GB of resident memory
according to `Sys.maxrss()`. These memory figures exclude the child.
All metric, sweep and interval rows matched the separate runs exactly.
The assertion requiring all 120 checks to pass failed as expected.

## Reproduction

The Windows runs used an Intel Core Ultra 7 265K, Julia 1.13.5,
FFTW.jl 1.10.0, FFTW_jll 3.3.12+0, MPI.jl 0.20.29 and
SpectralOperators 0.1.10. Julia, FFTW and BLAS each used one thread.
Other jobs shared the workstation. The EMPIC solver paths were unchanged
from `7da6b5fc`. The revised validation and benchmark source files have
the following Git blob IDs.

| File | Git blob |
| --- | --- |
| [Runner](../../../validation/50_coupled_error_control/run.jl) | `32262a2b2ce79cf5bac2fa3dfc74a0b1ba4cc8d7` |
| [Reference](../../../validation/50_coupled_error_control/reference.jl) | `e88f2d0ac2016960f7712155af5c6b110c52abb6` |
| [Diagnostic](../../coupled_convergence.jl) | `cab9d3085d575f4e547c65b1bf67612735cfcda4` |

Run these commands at the repository root with the validation dependencies
installed. Use a fresh output directory. The final assertion in the first
command reports the original four failed step orders after writing all CSVs.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$output = Join-Path $env:TEMP ("coupled-" + [guid]::NewGuid())
julia --startup-file=no --threads=1 --project=validation -e 'include("validation/50_coupled_error_control/run.jl"); r = case_50_coupled_error_control(only(ARGS); names=keys(_COUPLED_PROFILES)); foreach(println, filter(x -> x.status == "fail", r)); @assert all(x -> x.status == "pass", r)' $output
julia --startup-file=no --threads=1 --project=validation benchmark/coupled_convergence.jl box_pcs icn_box_pcs line_ngp event_line_ngp plane_cic icn_plane_cic plane_tsc icn_plane_tsc plane_pcs icn_plane_pcs
```

The second command writes to `results/`. It reports orders for diagnosis.
The validation runner owns the pass or fail decision.
