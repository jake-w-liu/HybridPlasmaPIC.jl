# CUDA hybrid Fourier differentiation, dispersion and population identity

Runs on 2026-12-29 used Julia 1.13.5, SpectralOperators 0.1.10, an
NVIDIA RTX PRO 4000 Blackwell with driver 596.36, one Julia thread and
one BLAS thread. CUDA scalar indexing was disabled throughout. The
baseline was `9b4491ca2f93f685ea751a21ff9e96f8fb89df7f`. The initial runs tested the first Fourier correction and owner
checks. The integrated runs below also exercise the CGL changes
and exact continuation of older files.

## A unit signal on a large background

On a periodic grid of unit spacing, place one CIC marker at each node,
with q = m = Te = 1. Let n = By = A + δ, Bx = 1 and Bz = 0.75. For
constant A = 1.25 and δ = 0, the initial current, pressure gradient and
electric field are exactly zero. Resting ions should remain at rest. For
a Kronecker pulse δ at the origin, both ∂x p and Jz equal the derivative
of that pulse. Along the x axis the reference is

```text
-(4π/N²) sum(j sin(2πjx/N), j = 1,…,floor((N−1)/2)).
```

Every other x line has zero derivative. Set A to 2²³ in Float32 or 2⁵²
in Float64 so that the unit change survives rounding.

The [sweep](sweep.jl) used N = 11, 17, 19, 29, 31, 37, 53 and 127
with a Float64 line, a Float32 N × 3 grid and a Float64 N × 3 × 2
grid. The [original](sweep-before.txt) and [corrected](sweep-after.txt)
CUDA.jl 6.6.0 results below are maxima over each precision. This sweep
used a Float64 sine reference and one equilibrium step of 1/16.

| Maximum absolute discrepancy | Original | Corrected |
|---|---:|---:|
| Float32 uniform gradient and current | 2.23624e-7 | 0 |
| Float64 uniform gradient and current | 9.04812e-16 | 0 |
| Float32 velocity at rest | 1.43191e-8 | 0 |
| Float64 velocity at rest | 6.01181e-17 | 0 |
| Float32 pulse gradient | 1.83732 | 3.17758e-7 |
| Float32 pulse current | 1.83732 | 2.39417e-7 |
| Float64 pulse gradient and current | 3.18768 | 4.56579e-15 |

The [permanent test](../../../test/device/cuda_hybrid_null.jl)
uses a separate 160-bit sine sum, a pulse repeated along transverse
lines and independent parity classes on the even axis. After the
initial cuFFT correction, [three checks still failed](diagnostic-failure-641.txt)
on CUDA.jl 6.4.1. Host FFT roundoff gave a divergence of 0.21656859
for a solenoidal 53 × 7 Float32 field. Applying the same subtraction
before the host FFT restored zero. A longitudinal perturbation must
still give the analytic nonzero result to 64 machine epsilons. The
checks also exercise a full Nyquist Laplacian, a corrupt current,
changed marker counts, both restart formats and the next step.

The correction targets large components in the operator nullspace.
It does not eliminate general Fourier roundoff. Exact continuation
of older files requires the original FFT inputs.

## Signed waves and particle shapes

The [dispersion benchmark](../../cuda_hybrid_wave.jl) uses independent
[shape gains and frequencies](../../../docs/CUDA_CARTESIAN_HYBRID.md#coupled-ion-and-whistler-dispersion)
for both signed branches. The original CIC cases remain. New cases
use all four shapes at 11 × 3 × 2 in Float32 and PCS at 11 × 3 in
Float64. Each uses two field subcycles, amplitude 1/1024, final time
1 and steps 1/8, 1/16, 1/32. The velocity time is 1 − h/2.

| Observable across the 16 signed cases | Measured | Required |
|---|---:|---:|
| Magnetic temporal orders | 1.9729–2.0042 | 1.8–2.2 |
| Velocity temporal orders | 1.9657–2.0917 | 1.8–2.2 |
| Finest relative field error | ≤ 7.252e-5 | < 1e-3 |
| Finest relative velocity error | ≤ 9.697e-5 | < 1e-3 |
| Finest frequency error | ≤ 5.742e-5 | < 1e-3 |
| Density error at all levels | ≤ 1.550e-6 | < 1e-5 |
| Maximum divergence at all levels | ≤ 6.335e-10 | ≤ 128 eps(T) per case |
| Finest separation from the ideal Alfvén frequency | ≥ 0.10078 | > 0.05 |
| Finest separation from the opposite sign | ≥ 0.86183 | > 0.5 |
| Finest TSC and PCS separation from unit gain | ≥ 0.02944 | > 0.01 |

The shape gain applies to node-aligned loading. This is a temporal
refinement at fixed spatial resolution.

## Publication and resource measurements

Replacing a D1 Float64 population by a distinct object sharing every
device array left the caller at x = 0 while the replacement advanced
to x ≈ 1/32 in the [original run](before-660.txt). The [reproducer](identity.jl)
covers hybrid, ordinary electrostatic and proper-velocity electrostatic
steppers. The [identity tests](../../../test/device/cuda_explicit_owners.jl)
also cover CAM-CL and Float32, the zero interval, initialization,
both readers and writers, context and stream restoration, unchanged
files and successful reuse.

The [meter](cost.jl) warms each operation once and takes the median
of seven synchronized operations on one evolving stepper. The table
pairs [original](before-660.txt) and [corrected](focus-660.txt) results
with CUDA.jl 6.6.0. Each counted step also had 51 downloads of 24
bytes and no observed upload.

| Grid and precision | Other downloads | CPU allocation bytes | GPU allocation bytes | Step ms |
|---|---|---:|---:|---:|
| 257 Float64 | 46 → 13 of 8 bytes | 137415 → 109031 | 736 → 208 | 9.27 → 17.35 |
| 53 × 7 Float32 | 21 → 8 of 4 bytes | 113760 → 102112 | 168 → 64 | 15.18 → 12.90 |
| 127 × 32 Float32 | 21 → 8 of 4 bytes | 114544 → 105264 | 168 → 64 | 9.00 → 12.16 |

The counter observes Array to CuArray and CuArray to Array copies
through the instrumented Julia methods. Explicit snapshot downloads
and a 1028-byte round trip serve as positive controls. The probe
does not observe all driver activity. CUDA.@timed reports allocation
traffic. Sys.maxrss includes compilation and preceding tests.
Neither measures peak device residency. The host and GPU were shared
and the timings varied in both directions.

## Reproduction

Use an environment with this repository developed locally, CUDA.jl
6.6.0 or 6.4.1 and MPI.jl for the test helpers. Run outside MPI. From
this directory on PowerShell, set `JULIA_PROJECT` to that environment.

```powershell
$env:OPENBLAS_NUM_THREADS = 1
$env:OMP_NUM_THREADS = 1
$env:MKL_NUM_THREADS = 1
$flags = @('+1.13.5', '--startup-file=no', '--compiled-modules=existing', '-O1',
           '--threads=1,0', '--check-bounds=yes', '--heap-size-hint=1G')
julia @flags sweep.jl
julia @flags identity.jl
julia @flags cost.jl
julia @flags checks.jl
```

Use the same three standalone probes with the environment pointing to
the baseline tree. Run the checked driver only with the corrected tree.
The [6.6.0 log](focus-660.txt) covers 948 assertions. The [6.4.1 log](focus-641.txt)
covers 1187 assertions, including 239 existing Cartesian CGL checks
via `checks.jl --cgl`.
Sweep logs omit the private project path. The diagnostic failure
extract omits stack traces.

## CGL pressure on derivative lines

The pressure need only be constant along the axes used by its own
derivative. For an axial unit field and zero perpendicular pressure,
a density variation across the field should produce zero force.
With the first centering scheme the maximum spurious force for the
53 × 7 axial case was 1.60309 in Float32 and 2.55058 in Float64.
Applying separate axis rules to the principal pressures and to
each independent or reused stress removed the [original forces](cgl-before.txt).
All twelve [revised comparisons](cgl-after.txt) on 6.6.0 gave
exactly zero force and E. The original measurements used the initial
gradient rule. The revised measurements used the specific axis
for each pressure. See [cgl.jl](cgl.jl) for the six measured cases
and six other equilibria. Run from the checkout root. These log
extracts stop before the separate package tests. Across 15 calls
per timed case the median host allocation increased by 192–864
bytes. The largest increase in median time was 9.4% on a 53 × 7 × 3
Float64 mesh. This is a cost of the additional checks.

## Earlier records and measured copies

[traffic.jl](traffic.jl) uses CUDA profiling with copy instrumentation
disabled in the Julia probe. Run by absolute path from each checkout
root with the same flags as above. Create a directory per CUDA.jl
version. Use `write DIRECTORY` with the hybrid code at `8e93ed5d`
and `check DIRECTORY` with this change. The intermediate `read` mode
records outcomes without requiring acceptance of an older file.

| CUDA.jl | Old writer | First centering attempt | Integrated check | Focused tests | Package selection |
|---|---|---|---|---|---|
| 6.4.1 | [write](r510prior641.txt) | [read](r510current641.txt) | [144](r525compat641.txt) | [1,232](r525check641.txt) | [1,278](r525suite641.txt) |
| 6.6.0 | [write](r510prior6.txt) | [read](r510current6.txt) | [144](r529compat6.txt) | [1,232](r529check6.txt) | [1,278](r529suite6.txt) |

The first correction refused all 18 older files per version on
exact derivative replay. A new Fourier tag now distinguishes
centered transforms. An absent tag preserves the earlier arithmetic
through advancement and another save. The check compares the full
restored snapshot for stages 0, 1 and 2, the next state from stages
0 and 1 against the earlier writer, and both continued copies at
all three stages. Successful initialization resets the tag.
A first attempt at the compatibility change gave 18 missing-field
errors in the Cartesian electrostatic extent tests on 6.6.0. Only
hybrid steppers now read the legacy flag. The integrated tests
passed unchanged. The package selectors were `device/cuda_hybrid`,
`device/cuda_cartesian_cgl` and `device/cuda_camcl`. The focused
checks used `checks.jl --cgl`. Earlier focused repetitions are in
[r507check6](r507check6.txt) and [r507check641](r507check641.txt).

The profiles of a warmed new step on both CUDA versions show
1,600 → 1,336 bytes crossing the host boundary for 257 Float64
nodes and 1,316 → 1,264 bytes for both Float32 grids. These totals
include one 8-byte upload per step. Each remaining transfer was
at most 24 bytes. The first 257-node timing above exceeded the
1.5 ratio screen. The corresponding integrated 6.6.0 time was
8.35 ms. The runs shared the machine, so no speedup or controlled
timing qualification follows from those samples.
