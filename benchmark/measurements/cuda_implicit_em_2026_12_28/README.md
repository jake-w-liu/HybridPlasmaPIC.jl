# Cartesian implicit Maxwell block on NVIDIA

The [field test](../../../test/device/cuda_spectral_maxwell.jl)
advances a prescribed raw current and two charges on periodic grids
with 9, 9×7 and 9×7×5 nodes. It exercises the field solve in isolation.
An odd number of points on each axis leaves only one zero derivative
mode. The time step is 1/8 and c = 2. On the nonzero Fourier mode
k = (1,…,1) the polarization is e = (−k₂,1,0), with omitted components
of k set to zero. The opening electric field is e cos(k·x).
The charge changes from zero to sin(k·x)/8. The raw current combines
a uniform drift, a transverse part e cos(k·x)/4 and a longitudinal
part 3k cos(k·x).

The expected current replaces 3k with k/|k|² and keeps the uniform
drift. For a = h²c²|k|²/4 the expected transverse electric factor is
(1 − a − h/4)/(1 + a). The independent check tests all components,
the two stored midpoint fields, Maxwell residuals, continuity,
Gauss's law and magnetic divergence. Removing the first component
of the corrected current must give the predicted Ampère error.
A nonzero mean charge change must register in both continuity and
Gauss's law. A nonfinite current must fail.

Both [CUDA.jl 6.4.1](sp199641.txt) and [6.6.0](sp1996.txt) passed
126 assertions outside MPI on an RTX PRO 4000 Blackwell, driver
596.36. Float32 and Float64 grid arrays use ComplexF64 cuFFT batches.
The acceptance bounds on this test are 2e−6 and 5e−13 respectively.
Use Julia 1.13.5 with the CUDA project resolving this source checkout.

    julia --startup-file=no --threads=1,0 -O1 --heap-size-hint=2G --check-bounds=yes --project="$project" test/device/cuda_spectral_maxwell.jl

## Separated charge scales and spatial symmetries

On a nine-node line of length 2π, hold unit charges of opposite signs
at the first two nodes. Add h and −h at the next two nodes, with
h = 2⁻⁶⁵. The two moving charges have a represented rate of ±1.
The initial implementation transformed the opening and closing
densities separately. Their spectra rounded to the same values on
the Float32 control, giving nine zero current entries and a maximum
error of 0.3354159. Taking the difference at each node before the
transform recovers the signal. The test compares with a direct
four-term sine series at every node.

There is a second source of error on odd grids. A computed transform
of a spatial constant can contain small nonzero modes. In a uniform
drift this led to a spurious magnetic force and a rejected Float32
step. Handling a constant across the entire domain repaired that case.
PCS in two and three dimensions exposed a separate failure when a
field varied along only one axis. In the 5×3 Float64 case the gathered
magnetic component was −1.52×10⁻¹⁵⁸. Its squared rotation coefficient
was subnormal. Each packed component now records the axes along which
any line varies. The transform sets exactly forbidden coefficients to
zero. It also removes the parallel component directly on an axial mode.
No small-amplitude cutoff is used.

The [6.4.1](fields211641.txt) and [6.6.0](fields2116.txt) field tests
passed 132 assertions each, including the original 126.

## Coupled spectral midpoint PIC on one NVIDIA device

These measurements used Julia 1.13.5 on an RTX PRO 4000 Blackwell
outside MPI. The two environments resolved CUDA.jl 6.4.1 and 6.6.0.
Scalar device indexing was disabled. The [solver guide](../../../docs/CUDA_IMPLICIT_EM.md)
describes the precision, geometry and stopping conditions.

### Charged transverse wave

Each node starts with one negative marker and a stationary positive
counterpart. Weights equal cell volume. The transverse box spacing is
1/2 in each added dimension, so the plasma frequency stays at one.
The real and imaginary parts of a circular mode give the two transverse
components. For electric amplitude E, the magnetic amplitude is
i k E / ω and the electron velocity is −i E / ω. The frequency obeys
ω² = 1 + 4 k² at k = 2π/9. The electric, magnetic and velocity references
derive from this relation independently of the nonlinear stepper.
The test also checks rejection of the vacuum frequency, pure plasma
frequency and a half-cycle phase reversal as explanations of the data.

At t = 1, halving the step from 1/2 to 1/4 and then 1/8 reduced the
maximum relative component errors from about 0.09517 to 0.02568 and
0.00655. The following extrema cover both CUDA versions and grids of
9, 9² and 9³ nodes. The midpoint reference uses the accumulated phase
2N atan(ω h / 2) over N steps. The energy calculation uses the stored
particles and fields independently of the device work sums.

| Storage | Temporal orders | Largest error against midpoint phase | Largest relative energy change |
| --- | --- | ---: | ---: |
| Float32 | 1.89007–1.97075 | 2.63e−7 | 2.37e−8 |
| Float64 | 1.89007–1.97074 | 1.15e−12 | 4.00e−15 |

Each [6.4.1 run](cp222641.txt) and [6.6.0 run](cp2226.txt) passed
136 Maxwell, 1,498 coupled, 180 wave and 90 oscillation and cost
assertions. The wave follows a resolved axial Fourier mode. This
test isolates temporal dispersion. It gives no order for a spatially
underresolved wave or a statistically sampled distribution.

### Cost and accuracy of a uniform oscillation

Four markers per cell have speed 1/8 transverse to the first axis.
A uniform background cancels their charge. The reference rotates the
field and velocity by 2 atan(1/16) per step. Steps 4 and 20 must meet
the original limits of 100 machine epsilons for electric field and
velocity and 32 for charge and magnetic field. CUPTI records step 5.
The medians below use synchronized steps 6 through 20, excluding
construction, file operations and host snapshots. Times varied with
workstation activity.

| Storage | Side | Initial 6.4.1 ms | Final 6.4.1 ms | Final 6.6.0 ms | Initial → final CPU bytes on 6.4.1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Float32 | 9 | 3.444 | 1.862 | 1.810 | 200511 → 133183 |
| Float32 | 17 | 3.526 | 10.388 | 6.593 | 200271 → 133519 |
| Float32 | 33 | 13.145 | 8.372 | 6.680 | 200367 → 133535 |
| Float64 | 9 | 4.599 | 2.252 | 1.878 | 229743 → 125215 |
| Float64 | 17 | 11.931 | 2.969 | 2.247 | 230159 → 124991 |
| Float64 | 33 | 17.029 | 12.875 | 10.173 | 230175 → 125039 |

The [initial implementation](base212.txt) failed six Float64 field
and velocity checks. Its timings describe the cost of a failed accuracy
control. The [relaxed update](cp213641.txt) resolved these six failures,
but charge errors of 9.77e−15 and 7.33e−15 still exceeded 7.11e−15
on the two larger grids. Carrying the low part of each Float64 position
through successive drifts [resolved both](cp217641.txt). The final
version also preserves signed DC contributions and checks the actual
Lorentz and Maxwell increments with directed rounding. Float32 at 17³
was slower despite fewer iterations. The results establish no general
speedup or multi-GPU scaling.

The initial trace used four iterations and 133 kernels in Float32,
six and 189 in Float64. All six final cases used two iterations,
79 kernels and zero newly allocated GPU bytes in the measured steps.
The solver already owns device workspaces, including 6,480 bytes for
nine signed sums. The initial three device-to-device velocity copies
disappeared. Transfers across the host boundary fell from 4,472 or
4,760 bytes to 4,184 bytes. The latter comprises eight 72-byte status
reports, 3,600 bytes of work digits and one eight-byte upload.

### Restart across the CUDA.jl versions

A fresh producer saves raw and archive states at steps 0, 1 and 2
and advances each once more to generate its reference. Another process
starts with no markers, restores both formats, checks a zero step and
continues. Only the CUDA.jl and cuFFT version strings are replaced in
the reference after checking them against the writer. All other fields
must agree exactly. Both directions passed, covering 72 restorations.

| Producer | Consumer | Assertions |
| --- | --- | ---: |
| [6.4.1](cross224write641.txt) | [6.6.0](cross224read641.txt) | 108 + 234 |
| [6.6.0](cross224write6.txt) | [6.4.1](cross224read6.txt) | 108 + 234 |

### Reproduction

Use separate Julia projects with the same checkout, CUDA.jl pinned
to each indicated version and MPI.jl installed. Run a single Julia
process outside MPI with `--startup-file=no --threads=1,0 -O1
--check-bounds=yes`. Set OpenBLAS to one thread. From the repository
root run these files with each project.

- `test/device/cuda_spectral_maxwell.jl` and `test/device/cuda_implicit_em.jl`
- [benchmark/cuda_spectral_implicit_wave.jl](../../cuda_spectral_implicit_wave.jl)
- [cost.jl](cost.jl)
- [cross.jl](cross.jl) with `write NEW_DIRECTORY` under one project,
  then `read NEW_DIRECTORY` under the other. Reverse the projects with
  another new directory.

The combined runs used separate Julia modules in one process for
the Maxwell, coupled, wave and cost checks. To reproduce the two
earlier cost controls, use a disposable copy of the commit introducing
this report and apply `git apply --unidiff-zero` to
[initial.patch](initial.patch) from the repository root. Run the cost
script alone. For the relaxed control also apply
[relaxation.patch](relaxation.patch) to that copy. Both are expected
to exit with failed assertions. The patches reconstruct only the
solver sources used for those experiments. The earlier passing
[coupled](cp206641.txt) and [wave](wave208641.txt) tests on 6.4.1 and
the [coupled](cp2066.txt) and [wave](wave2086.txt) tests on 6.6.0
predate the endpoint and oscillation controls. They are retained as
development records and excluded from the final counts.

## Validation before a step

On three points in a box of length 3/64 an edit of [0, a, −a] to the
longitudinal field with a = 32 machine epsilons was small enough for
the Maxwell update to project it away. Its maximum derivative was
about 19 times the opening constraint limit. A subsequent checkpoint
failed when it tried to replay that opening. Other controls changed
wave numbers in place, suppressed the induced field, or changed an
uncharged marker's metadata on both sides of the saved interval.

The solver now checks the opening constraints and last Maxwell residuals
and keeps independent copies of wave numbers, marker IDs, weights and
tags. Save and restore check for array aliasing across both endpoints.
The new checks cost one extra pair of batched transforms per boundary
check, one weight, one UInt64 and one UInt32 per marker, and one
additional wave number per axis node. Charge replay and the field
check share a status transfer.

The [6.4.1](ac238641.txt) and [6.6.0](ac2386.txt) runs each passed
136 Maxwell, 1,646 coupled, 180 wave and 90 oscillation and cost checks.
At all three sizes the uniform step transferred 4,184 bytes and had
no measured device allocations. At 33³ the Float32 median rose from
8.372 to 11.570 ms on 6.4.1 and from 6.680 to 7.138 ms on 6.6.0.
The checks add work and storage. The runs shared the device with
other tests, so these samples cannot isolate that cost.

## One status read per nonlinear trial

The midpoint and endpoint drifts carry the same status as charge,
current and velocity prediction. Both compensated paths write bounded
coordinates on failure. The first error survives the scatter, and the
trial cannot publish. The regression reaches a normal endpoint through
a subnormal midpoint twice. Both attempts must preserve the snapshot.
An exactly zero velocity component skips its current stencil.

[CUDA.jl 6.4.1](ac239641.txt) and [6.6.0](ac2396.txt) each passed
136 Maxwell, 1,654 coupled, 180 wave and 90 cost checks. The uniform
step still used two nonlinear trials. Across all six precision and
mesh combinations on each version, the number of 72-byte reports fell
from eight to six and the number of kernels from 95 to 93. Total
transfers fell from 4,184 to 4,040 bytes. No measured step allocated
device memory. Median host bytes fell in every row. Earlier and later
timings overlap other GPU tests. The reduction in launches did not
reduce elapsed time in every case.

| CUDA.jl | 33³ storage | Earlier ms | Later ms | Host bytes before → after |
| --- | --- | ---: | ---: | ---: |
| 6.4.1 | Float32 | 11.5704 | 8.1562 | 157663 → 156719 |
| 6.4.1 | Float64 | 13.4938 | 12.0851 | 155903 → 154895 |
| 6.6.0 | Float32 | 7.1378 | 8.1141 | 79583 → 78047 |
| 6.6.0 | Float64 | 10.9404 | 9.3965 | 77759 → 76511 |

Fresh processes passed all 72 restorations again. The
[6.4.1 writer](cpcr244write641.txt) and [6.6.0 reader](cpcr244read641.txt)
passed 108 and 234 checks. The [6.6.0 writer](cpcr244write6.txt)
and [6.4.1 reader](cpcr244read6.txt) passed the same counts.

The [cost test](cost.jl) now limits status reports to four per step
plus one per nonlinear iteration. The [6.4.1](ac250641.txt) and
[6.6.0](ac2506.txt) reruns passed 90 checks each with the tighter
bound and reproduced the six transfer and kernel counts per version.

## A half spacing in the Lorentz equation

A uniform transverse field initially equal to 1 advances by one
spacing due to a heavy beam. The mean of those two stored endpoints
rounds back to 1. A zero-weight tracer with q/m = 1024 sees an exact impulse of
1024 + 512ε for h = 1. Its nearest stored velocity is 1024, with
error 512ε. The default absolute limit is 64ε.

The original step [on 6.4.1](mb258641.txt) and [on 6.6.0](mb2586.txt)
reported 2⁻⁷⁹ and accepted the tracer. The integrated equation at
the two represented endpoints misses the limit by a factor of eight.
A second independent review found the same error.

The solver now encloses the mean of the two endpoint fields at
each stencil node. It applies the individual axis weights to that
interval and checks the full integrated Lorentz equation after the
ordinary midpoint predictor passes. The same status read used by
the Maxwell check verifies the endpoint bound. An excessive
bound rejects that trial. Files still carry the original predictor
receipt and replay must pass both checks. The [new test](../../../test/device/cuda_implicit_em.jl)
uses both signs in both storage precisions. A step at the exact
limit of 512ε succeeds. The preceding representable tolerance and
the default tolerance reject twice with identical state.

[6.4.1](mp266641.txt) and [6.6.0](mp2666.txt) each passed 136 field,
1,698 coupled, 180 wave and 90 resource assertions. A first kernel
prototype failed GPU compilation because a captured tuple required
dynamic dispatch. The tested implementation uses fixed tuples and
an immutable binding. The uniform step uses one more kernel per
charged mobile species on the provisional final trial. The six
cases per version still transferred 4,040 bytes in two trials and
allocated no device memory. At 33³ the Float32 and Float64 medians
were 11.867 and 14.260 ms on 6.4.1 and 10.535 and 16.013 ms on
6.6.0. All four exceeded the earlier medians on this shared device.

The [6.4.1 writer](mpcr269write641.txt) and [6.6.0 reader](mpcr269read641.txt)
and the [6.6.0 writer](mpcr269write6.txt) and [6.4.1 reader](mpcr269read6.txt)
passed 72 restorations. Each version wrote 18 raw and 18 reference
files byte identical to those from the preceding status optimization.
The archives include metadata and were checked by exact decoded
state and continuation. Earlier files that accepted a physically
inconsistent endpoint can now fail replay.
