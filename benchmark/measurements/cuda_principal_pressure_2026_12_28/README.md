# Axial pressure, periodic shapes and mixed heat transport on NVIDIA

These measurements use Julia 1.13.5 and an RTX PRO 4000 Blackwell
outside MPI, with one Julia and one BLAS thread and CUDA scalar
indexing disabled. The two [6.4.1](probes87641.txt) and
[6.6.0](probes876.txt) runs use the Cartesian solver at `1900be94`
with the seam and axial changes from `31ef65af` and `2b0886de` and
the mixed heat flux correction in this revision.

## Independent controls

* In the [original coordinate test](latest641.txt), a public position
  of zero with a residual −2⁻⁶⁰ wrapped to the full box width.
  The last node at field strength 2⁶⁰ contributed zero to a CIC
  gather. [The corrected shape](chart.jl) gave one at all three
  depths. Both runtimes passed the [44 additional checks](ties.jl)
  for four shapes, exact rational image sums, half-cell ties and
  nonbinary cell widths.
* Under a constant unit axial field the longitudinal CGL pressure is
  n³ when C∥ = 1. With C⊥ = 2⁶⁰ the rounded difference between the
  pressures eliminated this entire term. For n = (1, 2, 1, 1)
  the [original D2 and D3 results](cgl.txt) gave zero for
  the four-node derivative 7π/4 and ion kick −7π/512.
  Direct derivatives of the two principal pressures restore both
  values and the old policy remains readable. This comparison covers
  exact alignment. A finite inclination needs separate verification.
* For B = (1, 1, 1), write the positive tensor response as
  κ⊥g + (κ∥−κ⊥) B (B·g)/(B·B). Its first component for g = (1, −2.5, s)
  and conductivities (3, 1) is 2s/3. With g = (1, 5, s) and (1, 2)
  it is −s/3. Both [old responses](experiment.txt) vanished at
  s = 2⁻⁶⁰. The new numerator keeps both conductivities through the
  last cancellation. The [face test](../../../test/device/cuda_cartesian_faces.jl)
  also checks this residual in a full grid divergence.
* A [contrast sweep](sweep.jl) against a high-precision reference
  passed 31,128 checks on each runtime across both precisions, all
  coordinate permutations, field scales, signs and both orderings of
  the conductivities. The largest errors in units of grid epsilon
  were 1.549 uncapped, 34.500 with the constant limiter and 34.972
  with Spitzer transport, rounded up. The limit is 96 with no
  absolute allowance.

## Oblique wave

The [original wave](wave.jl) advanced pressure with constant velocity
and guide field over one unit of time. At 1, 2 and 4 RK4 steps,
[156 of 160 checks](mix3.txt) passed. Four spectral fits for the
less damped wave gave 3.645 against a minimum of 3.7.
For z = −π²/64 − iπ/2, R(z) the fourth-degree Taylor polynomial and
m equal steps, the grid maximum error is one quarter of the larger
absolute real or imaginary component of R(z/m)ᵐ − exp(z).
[Independent evaluation](results.py) predicts 3.64515144 on
the first interval. The CUDA solution differed from the polynomial
by at most one grid epsilon.

[Refining to 2, 4 and 8 steps](refined.jl) gave 3.8978–4.1564
with deviations below 1.699 grid epsilons. Both versions passed
160 checks under the same limits. The original misses are retained.
The earlier [6.4.1 run](latest641.txt) includes the failed seam
check. The [combined run](integrated6.txt) and the [formatted source
check](verify641.txt) overlap with these measurements.

## Synchronized medians

The [timing driver](cost.jl) exercises seven calls per policy
after warmup on a 4×4 grid. Each entry gives the earlier then
current arithmetic in milliseconds on the same build. The force
uses policies 1 and 2 and the heat rate uses policy 1 or 2 then 4.

| CUDA.jl | Grid precision | Axial force | Paired heat |
| --- | --- | ---: | ---: |
| 6.4.1 | Float32 | 0.600 → 0.458 | 0.0720 → 0.0719 |
| 6.4.1 | Float64 | 1.097 → 0.228 | 0.0975 → 0.0850 |
| 6.6.0 | Float32 | 0.609 → 0.355 | 0.0874 → 0.0864 |
| 6.6.0 | Float64 | 0.720 → 0.383 | 0.0758 → 0.0772 |

At 6.6.0, host allocations for the force fell from 9,312 to 6,016
bytes for Float32 and from 9,504 to 6,192 for Float64. The paired
heat rate allocated no device bytes in either precision. Profiled
coupled steps for both closures transferred at most 24 bytes per
copy involving the host. These short times on a shared workstation
do not establish performance on large grids.

## Reproduction

Run [verify.jl](verify.jl) with `--startup-file=no --threads=1,0
--gcthreads=1 --heap-size-hint=1100M` and the selected CUDA.jl
and MPI.jl project. Run `python results.py` to check the wave
prediction and summarize the retained logs. To repeat the coarse
trial, include [setup.jl](setup.jl) then [wave.jl](wave.jl) in a
separate process. Run `test/runtests.jl device/cuda_cartesian_coordinates
device/cuda_cartesian_cgl device/cuda_cartesian_faces` with the
same Julia options for the integration checks. The [6.4.1](tests87641.txt)
and [6.6.0](tests876.txt) runs each passed 807 assertions.
