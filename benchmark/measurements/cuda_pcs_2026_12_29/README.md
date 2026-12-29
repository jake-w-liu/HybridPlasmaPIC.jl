# Weak Landau damping with the Cartesian CUDA solver

## Question and reference

Can the resident electrostatic solver recover a published Maxwellian
pole on oblique grids, in both precisions, without choosing peaks by
their proximity to a known frequency?

[Cheng, Gamba and Morrison, section 4.1 and Table 2](https://arxiv.org/pdf/1209.6413#page=18)
give the positive frequency 1.41566 and damping magnitude 0.153359
for a unit Maxwellian, kλD = 0.5 and a cosine density perturbation
of 0.01. Their equation is linearized. The runs here advance the full
nonlinear PIC equations with stationary ions and the PCS shape.
The reported growth rate γ is negative for damping. Two
quadrature rules of the [case 37 dispersion relation](../../../validation/37_production_electrostatic_kinetic_damping/reference.jl)
give ω = 1.41566188860454 − 0.153359466909605 i.

## Experiment

The wave unit vectors are (1), (3/5, 4/5) and (1/3, 2/3, 2/3).
The box length on axis d is 4π divided by the corresponding component.
Every axis has one period. The code loads the longitudinal Maxwellian
with 128 or 256 midpoint velocities on [−7, 7], unit electron number
density and fixed neutralizing background. The transverse velocities
vanish. A plane-symmetric electrostatic solution depends on the
longitudinal marginal. This experiment leaves transverse thermal
motion and magnetized kinetics open.

Every cell has either one offset at the center or four equal weights
at 1/8, 3/8, 5/8 and 7/8 along its diagonal, for every speed. The
second rule uses four times as many markers as the first. Equal
spacing cancels the first three single-axis Fourier aliases of the
initial quadrature. It still admits mixed aliases. Both rules use
the same shapes, timestep, physics and peak estimator.

[run.jl](run.jl) records the absolute maximum of the longitudinal
electric field and the magnitude of the fundamental Fourier mode.
For each series it finds every interior local maximum, interpolates
in log amplitude using the two adjacent samples and fits peaks 4
through 10. Time zero is excluded. Frequency is π divided by the
least-squares time per peak. The slope of log amplitude against time
gives γ. There is no smoothing, frequency prior or peak merger.

These exploratory limits apply equally to both loads. Both fits
must have frequency error ≤2%, damping error ≤10% and
strictly decreasing fitted peaks. The frequencies must agree to
0.01 with one another, and likewise the damping rates. Duration 24
must fit within one quarter of the free-streaming recurrence time
2π/(k Δv). The maximum second harmonic divided by the maximum
fundamental must be ≤0.20. The additional checks on the mode Gauss
residual divided by perturbation amplitude and on warmed device
allocation are 64 machine epsilons and zero bytes, respectively.

## Observed limits

The center-only load failed 28 controls in 12 of 14 cases on each of
CUDA.jl 6.4.1 and 6.6.0. Both runs reported 210 passes, 28 failures
and zero errors. The earlier pilot on 6.6.0 failed the same checks. On
the 64-cell grid with 128 beams and h = 1/16, Float64 gave 12
local maxima of the grid field and 10 of the fundamental. The two
frequency estimates were 1.71418 and 1.41393. At h = 1/32 the
first estimate rose to 2.08662. The 256-beam and signed-charge
controls also failed. Both precisions passed at half amplitude.
The mode estimate by itself concealed the additional grid maxima.

The four-offset load passed all 272 controls in 16 cases on each CUDA
release. Both also passed the seven pole checks. The largest relative
frequency and damping errors were 1.966% and
8.074% respectively. The following rows use 128 beams, h = 1/16,
amplitude 0.01 and the ordinary charge sum.

| CUDA | Type | Grid | Max ω | Max γ | Mode ω | Mode γ | Step ms | Device pool MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 6.4.1 | Float32 | 64 | 1.412182 | -0.151948 | 1.413919 | -0.154205 | 0.359 | 3.00 |
| 6.4.1 | Float64 | 64 | 1.412245 | -0.151951 | 1.413935 | -0.154232 | 0.335 | 3.63 |
| 6.4.1 | Float32 | 32 × 32 | 1.399562 | -0.155592 | 1.405437 | -0.158168 | 3.192 | 44.05 |
| 6.4.1 | Float64 | 32 × 32 | 1.399654 | -0.155658 | 1.405434 | -0.158169 | 3.231 | 50.10 |
| 6.4.1 | Float32 | 24 × 24 × 24 | 1.387940 | -0.163283 | 1.389488 | -0.165693 | 124.756 | 1242.74 |
| 6.4.1 | Float64 | 24 × 24 × 24 | 1.387827 | -0.163362 | 1.389480 | -0.165741 | 174.037 | 1108.37 |
| 6.6.0 | Float32 | 64 | 1.412182 | -0.151948 | 1.413919 | -0.154205 | 0.292 | 3.00 |
| 6.6.0 | Float64 | 64 | 1.412245 | -0.151951 | 1.413935 | -0.154232 | 0.342 | 3.63 |
| 6.6.0 | Float32 | 32 × 32 | 1.399562 | -0.155592 | 1.405437 | -0.158168 | 2.315 | 44.05 |
| 6.6.0 | Float64 | 32 × 32 | 1.399654 | -0.155658 | 1.405434 | -0.158169 | 3.419 | 70.10 |
| 6.6.0 | Float32 | 24 × 24 × 24 | 1.387940 | -0.163283 | 1.389488 | -0.165693 | 116.274 | 756.74 |
| 6.6.0 | Float64 | 24 × 24 × 24 | 1.387827 | -0.163362 | 1.389480 | -0.165741 | 168.298 | 784.37 |

## Independent reduction

For the equal square or cubic meshes here, translating by any integer
cell vector whose components sum to zero leaves the initial plasma
unchanged. [plane.py](plane.py) follows one representative of each
such class. A longitudinal displacement s in direction u moves its
index on axis d by s u[d]² n/(4π). Convolution of the per-axis cubic
weights gives the weight of each possible sum of node indices. The
reduced field solve uses a one-dimensional NumPy transform and
multiplier −i/(m/2) on nonzero signed integer modes m, with zero
Nyquist response. Its kick and drift use the same physics as the
Cartesian run. This reduction includes the nonlinear self-force.

The [reduced calculation](plane.txt) reproduces the extra maxima
of the original load. Across the overlapping Float64 cases, the largest
absolute discrepancy in the fitted frequency or growth rate was
3.118e-12. This comparison tests the
discretization and estimator separately from the continuum pole.

[refinement.py](refinement.py) uses consecutive differences of
the **mode** estimates in this independent CPU calculation. Space
uses h = 1/16. The time study uses h = 1/8, 1/16 and 1/32.
These orders do not measure convergence of the field maximum or of
a complete set of three GPU levels.

| D | Cells per axis | n for time study | Spatial ω | Spatial γ | Temporal ω | Temporal γ |
|---|---|---:|---:|---:|---:|---:|
| 1 | 32, 64, 128 | 64 | 1.993 | 2.007 | 1.989 | 1.946 |
| 2 | 16, 32, 64 | 32 | 1.966 | 2.022 | 1.912 | 2.121 |
| 3 | 24, 48, 96 | 24 | 1.976 | 2.015 | 1.980 | 2.092 |

The [coarse D3 case](refinement.txt) with 12 cells per axis
produced only nine maxima. Its tenth peak is unavailable. The D2
case at 16 cells per axis missed both physical targets.

## Weight range and kernel cost

The [paired kernel observations](range/README.md) isolate the cost
of preserving individual outer cubic weights before their multiplication
by large inputs. The initial center-only load used the first trial.
Both offset rules then ran on both versions with the revised kernels
that skip the wider cube at exact knots and check compensated distances.
The final kernels are in 22978e1e. The largest shift between any of
the fitted quantities on the pilot and repeat center loads on 6.6.0 was
9.43 × 10⁻¹³. The two numerical studies have distinct
questions. The individual weight correction does not explain the
extra maxima of the center-only load. The independent model reproduces
those maxima in ordinary Float64 arithmetic.

## Reproduction

Use Julia 1.13.5 in an environment pointing to the package checkout.
The runs used a single RTX PRO 4000 Blackwell, Windows, driver 13.2,
one Julia thread, one BLAS thread and uninitialized MPI. The CUDA.jl 6.6.0 runs used runtime 13.5 and the CUDA.jl 6.4.1
runs used runtime 13.4. The Windows driver was 596.36.

Run from the package root. Set `HPIC_LANDAU_OUT` to a writable
directory for the complete field time series. Set `HPIC_LANDAU_SUB`
to 1 for the failing center-only experiment or 4 for the second rule.
Set `HPIC_LANDAU3=1` to include the large 24³ run with 7,077,888
markers under the second rule.

```sh
julia --startup-file=no --threads=1,0 --compiled-modules=existing -O1 --heap-size-hint=1500M --check-bounds=yes --project="$CUDA_ENV" benchmark/measurements/cuda_pcs_2026_12_29/run.jl
```

[results.csv](results.csv) stores fitted values and per-case
observations. [peaks.csv](peaks.csv) stores the three measured
samples for each fitted peak. [verify.py](verify.py) refits every
row with the Python standard library and checks the independent
Float64 reference. Its [final assertion](recheck.txt) reports the retained
physical failures and exits with code 1. There are 74 rows including
the 14 pilot cases and 1,036 three-sample peak windows. Run the two reference scripts with NumPy.

The setup time includes compilation on first use. Step times are
synchronized medians after five steps. They exclude the instrumented
field copies used for these observations. Host bytes and maximum
device bytes refer to the same warmed steps. Active bytes are a
single device-pool snapshot at the end of each case. Other tasks
shared the machine. These timings and snapshots do not establish
peak memory, host transfer volume or dedicated GPU throughput.
