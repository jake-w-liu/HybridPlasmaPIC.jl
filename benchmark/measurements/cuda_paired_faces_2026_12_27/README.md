# Paired face conduction on one NVIDIA GPU

The [field operator](../../../docs/CUDA_CARTESIAN_HYBRID.md#paired-face-conduction)
takes the mean of all one-sided discrete gradient energies. It accepts
isotropic and field-aligned conduction at constant coefficients.
All measurements used Julia 1.13.5 with one thread on the Windows
workstation, an RTX PRO 4000 Blackwell and driver 596.36. Scalar
indexing was disabled. The source was added to the Cartesian hybrid
solver from `b6271da7`. The separate writer used the same kernels
over `0a37f3c2`. Neither invokes the implicit Yee solver.

## Device checks and persistence

The [focused suite](../../../test/device/cuda_cartesian_faces.jl)
enumerates each of the 2ᴰ choices of one-sided gradient at every site
and scatters the local variation explicitly. It checks the resulting
rate, total heat, integrated quadratic form, uniform temperatures,
two indistinguishable rounded temperatures, vanishing coefficients,
rollback and both restart formats. A nonuniform transverse guide
drives the public trajectory. The direct heat checks vary every field
component, including the normal field.

An [early test run](face1reg-excerpt.txt) used a spatially varying
normal field in D1. The solver refused it. An inner test also intercepted
the intentional missing-direction error before its caller could check
it. A D3 nonsolenoidal seed hit a Boris guard. The public full-step
fixtures now use transverse variations. The direction check lets the
original error reach the caller. No solver tolerance changed.
[CUDA.jl 6.4.1 with bounds checks](face3reg.txt) and
[CUDA.jl 6.6.0](face36reg.txt) each passed 461 assertions.

The [writer](face2wr.txt) saved both initial and advanced states in
Float32 and Float64 in D1, D2 and D3 for schemas 15 and 16. In another
process the [6.6.0 reader](face2rd.txt) loaded all 48 files into
empty populations. Each restored state matched exactly except for
runtime provenance. The largest observed discrepancy after a further
step at half the interval was zero.

## Independent heat and wave checks

The [science driver](../../cuda_paired_conduction.jl) separates three
tests. In each, density is one, γ = 2, κ∥ = 1/4 and κ⊥ = 1/16.

* For temporal refinement, the first axis is at Nyquist and the others
  at π/2 in cell units. The guide field is (1,1,1). Inactive directions
  enter the magnetic norm. With unit spacing the positive decay rate is
  `[4 + 2(D−1)]/8 + (D−1)(D−2)/16`. One, two and four magnetic
  substeps at time 2.5/D gave temporal orders 4.284–4.766 against the
  continuous exponential. All discrete RK4 checks passed.
* A public step starts with a diagonal pressure wave and a parallel
  magnetic guide. The frozen velocity is proportional to the initial
  pressure gradient. All active components coincide, so magnetic
  induction vanishes. The reference uses a dense Fourier derivative
  for compression and advection and a separate second difference and
  squared centered difference for diffusion. The largest pressure
  discrepancies were 6.683 × 10⁻⁸ in Float32 and 1.111 × 10⁻¹⁶ in
  Float64, rounded up.
* The spatial check samples a diagonal wave in a box with period four
  on each axis. The original field is (1,−2,3). The discrete decay rate
  is `A [2 sin(π/m)/dx]² + C [sin(2π/m)/dx]²`, where A is the sum
  of the active diagonal conductivities, C the sum of the active
  off-diagonal entries and dx = 4/m. The continuum rate is
  `(A+C)(π/2)²`. All rates matched the separate discrete calculation.

**Four of the 168 original checks failed.** The [full CUDA.jl 6.6.0
run](face3phys.txt) retains all results and exit code 1. The required
pointwise spatial order is 1.8–2.2 for each refinement. Neither D2 nor
D3 passed from 8 to 16 cells per axis in either precision.

| Dimension | Exact symbol, 8→16 | Float32 | Float64 | Float32, 16→32 | Float64, 16→32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.9778 | 1.9776 | 1.9778 | 1.9925 | 1.9944 |
| 2 | 0.9821 | 0.9838 | 0.9821 | 1.8359 | 1.8197 |
| 3 | 1.7337 | 1.7341 | 1.7337 | 1.9418 | 1.9376 |

The leading error is proportional to A + 4C. In D2,
A = 43/224 and C = −12/224. Their combination is only −5/224.
The two terms enter with different higher-order corrections. Evaluating
the symbol above at each spacing reproduces the coarse order loss
without executing any particle or time integrator.

An [additional CUDA.jl 6.4.1 study](face3ref.txt) passed 120 checks.
It uses 16, 32 and 64 cells for the projected mode, measuring orders
1.820–1.999. With all guide components positive, the original 8, 16
and 32 pointwise study gives 1.928–1.995. Both use the same order
interval. The printed pointwise Float32 D2 mixed-sign errors also give
only 1.600 between 32 and 64. The discrete error reaches 1.423 × 10⁻⁵
in the Float32 refinement, where differencing amplifies rounding in
the sampled pressure. The additional results leave the original
pointwise misses open.

## Reproduction

Use a Julia project containing CUDA and the checkout. For the bounds
run put `--check-bounds=yes` before `test/runtests.jl`. Supply a new
directory to the writer and keep it for the reader. Use the two CUDA
environments in sequence.

```sh
julia --startup-file=no --threads=1 test/runtests.jl device/cuda_cartesian_faces
julia --startup-file=no --threads=1 benchmark/cuda_hybrid_restart.jl write DIR paired
julia --startup-file=no --threads=1 benchmark/cuda_hybrid_restart.jl read DIR paired
julia --startup-file=no --threads=1 benchmark/cuda_paired_conduction.jl
julia --startup-file=no --threads=1 benchmark/cuda_paired_conduction.jl --refine
julia --startup-file=no --threads=1 benchmark/cuda_paired_conduction.jl --cost
```

## Cost of a public step

Both methods start with a diagonal cosine and 4,096 markers on 4,096
cells. We synchronized three warm steps and 15 timed steps at dt = 1/128,
then traced step 19. Each pair below gives spectral followed by paired
face conduction. Both runs include the same particle operations, electron
advection, four RK stages and endpoint checks. The different diffusion
symbols give different physical errors. The timings compare work at fixed
resolution on a shared machine.

| CUDA.jl | Grid | Median ms | Median host allocation, bytes | Median CUDA allocation, bytes |
| --- | --- | ---: | ---: | ---: |
| [6.4.1](face3cost.txt) | 64² Float32 | 14.991 → 10.970 | 410,928 → 377,360 | 1,024 → 896 |
| 6.4.1 | 16³ Float64 | 23.473 → 18.977 | 459,710 → 415,806 | 1,560 → 1,400 |
| [6.6.0](face36cost.txt) | 64² Float32 | 18.445 → 10.565 | 170,400 → 154,112 | 264 → 232 |
| 6.6.0 | 16³ Float64 | 22.500 → 17.426 | 205,342 → 185,566 | 792 → 696 |

CUPTI recorded 117 → 109 downloads. This saves four scalar means
and four 24-byte status records. Each full trace also showed an
eight-byte upload and eight internal copies of one grid each. No
complete field or particle vector crossed the host boundary during
those steps. Live pool readings were equal between methods in 6.4.1
and increased across the successive cases in 6.6.0. The logs record
process-wide readings. They cannot isolate a solver's peak footprint.
