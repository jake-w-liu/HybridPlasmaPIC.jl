# A nonlinear wave on one NVIDIA GPU

[segment_wave.jl](segment_wave.jl) checks the charge, Gauss, motion and migration kernels of the periodic D1/3V slab. The logical segments occupy separate device buffers on one physical GPU. The host relays the charge and electric halos, combines scalar reductions and forwards compacted packets between segments in source order. No MPI call is made. Complete particle and field downloads are observations only. This experiment leaves physical multi-GPU and multi-node transport, stream isolation, restart, failure recovery and scaling open.

From a Julia environment that develops the checkout and contains CUDA.jl, run

```sh
julia --startup-file=no --threads=1 --check-bounds=yes --project=GPU_ENV segment_wave.jl
```

With no arguments the driver runs four studies. Append any subset of `time shift mesh noise` to run those studies alone. The optional environment variable `HPIC_EXPECT_ROOT` points to the checkout to require. Each run records the source directory, Julia and CUDA versions, driver, runtime and physical device UUID. Scalar GPU indexing is disabled. Timings include compilation and diagnostic downloads. Process RSS and the CUDA pool reading are observations, with the latter taken after the selected study.

## Analytic phase and energy

Let the domain length be 16 with 32 cells of width d = 1/2. The uniform background contributes charge density +1. Place an electron with q = −1, m = 1 and weight d at each cell center plus (−1)^j A, using zero-based cell indices j. Set A(0) = d/8 and A′(0) = 0. The transverse velocities are passive. For 0 ≤ A < d/2 let u = A/d and define F by

| Shape | F(A) |
| --- | --- |
| CIC | A |
| TSC | A(1−u) |

For CIC the two markers adjacent to an even node each contribute charge −(1/2−u). For TSC the four contributions to that node sum to −[(1−u)² + u²]. After adding the background, the charge alternates between ±2F/d. The zero-mean Gauss solution is E[j] = (−1)^j F. CIC gathers this face directly. TSC gives weights 1−u and u on opposite signs, so its force amplitude is −F(1−2u). Both shapes therefore satisfy

```text
A″ = −F dF/dA
A′² + F(A)² = F(A₀)² .
```

At t = 1 the CIC reference is (A₀ cos(1), −A₀ sin(1)). For TSC substitute A = A₀ cos θ into the energy integral, writing η = A₀/d and c = cos θ. Then

```text
(dθ/dt)² = [1−η(1+c)] [1+c−η(1+c²)] / (1+c).
```

Integrate its inverse square root in θ by composite Simpson quadrature and bisect to t = 1. References with 1024 and 2048 panels must agree within 5 × 10⁻¹⁵. Eight uneven segments ending at cells 2, 5, 7, 10, 16, 20, 27 and 32 use the same initial phase. With 8, 16, 32 and 64 steps the normalized phase error, face error and largest relative longitudinal energy drift must each fall at order 1.85 to 2.15. Their last errors must be nonzero and below 10⁻⁴. Reversed charge in the kick, an omitted final kick and the unfiltered TSC field are discriminators.

## Direct migration

At eight steps per unit time, add a common drift that moves all markers by either +41 or −39 cells in every step. Each discrete endpoint is an integer-cell translation of the stationary run. The comoving displacement in cell j remains strictly inside that cell. The net winding charge and spatially averaged current impulse must both equal −d times the signed shift. Their difference from this prediction must remain below the phase limit times A₀. The transverse velocities, complete high-bit IDs and tags and marker weights must survive exactly. Use these uneven inclusive upper bounds

| Segment count | Upper cell indices |
| ---: | --- |
| 2 | 13, 32 |
| 4 | 4, 11, 16, 32 |
| 8 | 2, 5, 7, 10, 16, 20, 27, 32 |

These are tests at the discrete endpoints of a common step. No continuum translation symmetry at intermediate time is assumed. Normalize errors in phase, field and modal symmetry by A₀. Require less than 2 × 10⁻¹⁰ for Float64 and 0.003 for Float32. Projected Gauss limits remain 1024 and 64 units of machine epsilon, respectively.

## Mesh and sampling

Load N = 16, 32, 64 and 128 cells at fixed length with 128 quiet midpoints per cell. Give each marker weight L(1 + a cos(kx))/M, where a = 1/4, k = 2π/L and M is the total marker count. Project −ρ on the nodal cosine and −E on the face sine. Normalize by a and a/k respectively. The integrated shape yields sinc(1/N)^p and sinc(1/N)^(p−1) with the normalized sinc and p = 2 for CIC or 3 for TSC. The face factor loses one power because of the exact symbol of the discrete divergence. Both deviations from unity must fall at order 2 ± 0.1 and finish below 0.0005.

For marker noise keep 32 cells and repeat both projections with 512, 2048 and 8192 independent uniform markers over the same 64 Xoshiro seeds. Measure RMS relative to the integrated shape response. A single unfiltered sample of 2(1 + a cos(kx)) cos(kx)/a has variance 2/a² + 1/2. Require the RMS times √M within 30% of that standard deviation, allowing finite shape width and ensemble uncertainty. The slope across the factor of 16 in particle count must be −0.5 ± 0.12.

## Results

The [predeclared controls](contract.md) cover both precisions for
migration and Float64 for time, mesh and sampling. The
[serial arithmetic check](host.jl) used the physical formulas
at `71fcbbbb` with ordinary serial additions and host reductions.
It compared 144 snapshots to the qualification reference in
[the original review](a258host.txt) and [the independent repeat](r665host.txt).
The largest recorded discrepancy was 3.265 × 10⁻⁷ in Float32
and 5.552 × 10⁻¹⁷ in Float64. To repeat on Julia 1.13.6, run
from the root of that checkout with a project pointing at it,
`OPENBLAS_NUM_THREADS=1` and the absolute location of this folder
in `STUDY`. The line ranges in the host driver refer to that revision.

```sh
julia --startup-file=no --threads=1,0 --compiled-modules=existing --heap-size-hint=1300M -O1 --check-bounds=yes --project="$PROJECT" "$STUDY/host.jl"
```

The following observations come from separate device runs on an
RTX PRO 4000 Blackwell, driver 596.36 and Julia 1.13.6 outside MPI,
with a single Julia thread and one BLAS thread. The first checkout
had the slab code at `71fcbbbb` plus unrelated implicit EM edits.
The repeat used an archive of `71fcbbbb` and the formatted driver.
Only paths and the device UUID have been masked.

| CUDA.jl | Runtime | First run | Repeat |
| --- | --- | --- | --- |
| 6.4.1 | 13.4 | [Device](r661wave641.txt) | [Device](r665wave641.txt) |
| 6.6.0 | 13.5 | [Device](r661wave6.txt) | [Device](r665wave6.txt) |

| Shape | Time orders | Mesh orders | Noise exponent | Maximum translated error, Float32 | Float64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CIC | 2.0001–2.0021 | 1.9944–1.9999 | 0.52608 | 0.000175 | 1.28 × 10⁻¹³ |
| TSC | 1.9990–2.0002 | 1.9910–1.9997 | 0.52609 | 0.000396 | 1.13 × 10⁻¹² |

The time columns include phase, electric field and maximum energy
drift. The mesh and noise columns include both projections.
For each run the 24 moving cases crossed segment boundaries
4,608 times. Both winding totals agreed exactly with the
integer-shift prediction. The largest projected Gauss defect
in the translated states was 9.314 × 10⁻⁹ or less in Float32
and 2.429 × 10⁻¹⁷ or less in Float64. Reversing the force or
omitting the second kick produced a phase error above 0.32.

[Recompute](verify.py) all orders, counts and comparisons with
`python -B "$STUDY/verify.py"`. These runs have one physical
device and a host relay. Rank communication and scaling remain open.
