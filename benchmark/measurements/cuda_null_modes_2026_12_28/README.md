# CUDA periodic images, projected charge and electric work

The [original run](before.txt) used a private archive of
`2a56e9cc5349faed95e16143a4c738cd687a5ee1`. These are shared-workstation
measurements on an RTX PRO 4000 Blackwell with Julia 1.13.5, one Julia
thread and one OpenBLAS thread. CUDA.jl 6.6.0 used runtime 13.5 and
CUDA.jl 6.4.1 used 13.4. All tests ran outside MPI with scalar indexing
disabled.

## Signed periodic images

In a four-cell unit mesh, a marker at `prevfloat(-0.5)` lies closer
to node −1 than to node zero. Adding four rounded the position to
3.5 in both precisions. NGP then gathered from node zero. A CIC marker
at `-eps(T)/8` gave zero weight to node −1.

The device now checks the addition residual. An exact primary image
keeps the same chart as its positive copy, including the two images
at ±L/2. For an inexact image the displacement from node n is the
signed remainder plus `L − n dx`. The reflected cardinal spline uses
that small displacement directly and reverses the NGP tie rule before
mapping its indices back. The [public coupling tests](../../../test/device/cuda_coupling.jl)
put the reciprocal of a single plane's nonzero weight on that plane.
The selected gather and the corresponding plane sum of the deposition
must both equal one. The experiment separates a lost tail, a reversed
tie and an omitted width residual in both precisions and D1–3.

## Poisson fields

The periodic odd derivative has zero symbol at DC and at an even axis's
Nyquist mode. A field constant on each joint parity class contains
only products of those null modes. Sending a large member of that
space to cuFFT leaked roundoff into resolved modes before multiplication
by the Poisson symbol. At 71 nodes and constant charge `1/eps(T)`,
the maximum electric magnitude was 15.327673 in Float32 and 4.817696
in Float64. A unit charge-to-mass tracer of zero weight at x = 1
reached velocities 0.022510136 and −0.0090123704 after dt = 0.01.
The same failure appeared in D2 and D3.

The magnitude reduction now returns two scalars, the peak magnitude
and the largest absolute difference from the first entry in each
cell's parity class. If the second is no larger than the first times
`sqrt(eps(T))`, the solver removes the reference from classes whose
reference magnitude exceeds twice the largest difference. In these
classes the operands are within a factor of two and subtraction is
exact. The remaining classes have magnitude at most three times
the measured spread, with a factor of four used for FFT headroom.
The subtraction changes only a null mode. The original charge is
retained for diagnostics and replay. This targeted conditioning leaves
the original input to the ordinary solve in place. It does not provide
arbitrary-precision accuracy for general spectral cancellation.

The [sheet checks](../../../test/device/cuda_electrostatic_cartesian.jl)
combine a unit perturbation at x = 1 with multiple large and small
parity classes on a mesh with seven longitudinal cells. The independent
electric field is the sum of `sin(2π k (x−1)/7)/(π k)` over k = 1, 2, 3.
This detects a wrong sign, a missing resolved mode and a projection
that removes only one common offset. The checks cover both charge
policies and all dimensions and precisions. The [specialized D1 tests](../../../test/device/cuda_electrostatic.jl)
exercise classical and proper velocity, both restart forms and the
next accepted interval.

## Proper momentum near reversal

The [independent experiment](reversal.jl) places two equal marker
clouds two cells apart in a four-cell periodic domain. They contribute
only DC and Nyquist charge. A third cloud of weight w at x = 1 gives
the field (−w/π, 0, w/π, 0). The time step and weight almost reverse
the first two proper velocities. Both moving clouds drift exactly
three cells and meet the middle cloud at x = 1, where the second
kick vanishes. The reference subtracts their initial and final
relativistic kinetic energies with 256-bit arithmetic, using the
proper momenta actually stored by the solver.

The [original solver](reference6.txt) erred by 6.25% to 18.75% in
the signed work across ten cases. With initial speed 1.625 and
weights of 2⁵² the work was 5.281250000000002. The independent
value was 6.500000000000001. Dividing the two opposite velocities
by their largest magnitude before adding them lost most of the
significant bits of their sum. When their normalized sum has
magnitude at most `sqrt(eps(Float64))` the solver now adds them
before division. Their magnitudes then differ by less than a factor
of two, which makes that addition exact.

The [resident tests](../../../test/device/cuda_electrostatic_work.jl)
also take a second step. This exchanges the outer positions, returns
the proper velocities to their initial values and reverses the
sign of the work. The checks cover restart at the intermediate
boundary, the next step, and rejection of a one-ulp change in work
with the destination left intact.

The [6.6.0](work6.txt) and [6.4.1](work641.txt) runs each reproduced
the ten original states. Every work measurement agreed to within one
ulp of the reference. Both runs passed 50 checks in this probe.
Each run then passed 864 assertions in the specialized D1 suite
and the new work tests. Four more comparisons on each version
replayed an ordinary proper-velocity raw file and archive written
by the original 6.6.0 solver through the next accepted interval.

## Compatibility

The [historical writer](write.txt) saved twelve ordinary problems using
CUDA.jl 6.6.0. The [6.4.1 reader](read641.txt) matched both the saved
boundary and the following accepted step across all 24 raw files and
archives. The reader used one marker in place of the writer's three
where counts can change. The specialized proper solver kept its three
markers. Comparisons omit the runtime identification of the reader.
Older records containing the erroneous field or a work receipt affected
by the reversal fix can fail the existing bitwise replay rule. No schema
or acceptance threshold changed.

## Physical profiles

Before the reversal fix, the [first 6.6.0 pass](suite6.txt) covered the public coupling and
motion calls, tensor and launch primitives, order-preserving source
reductions and all four electrostatic files. It passed 59,762 checks.
An additional check of exact primary images motivated the final
odd-grid tie guard. The [6.6.0 rerun](profile6.txt) passed 1,888 public
coupling checks, including six more pairs of positive and negative
images. All 39 original constant-source cases gave zero longitudinal
electric field and unchanged tracer velocity on [6.6.0](profile6.txt)
and [6.4.1](read641.txt).
The [6.4.1 pass](profile641.txt) before the reversal fix passed 59,768 checks in the
eight files, including the six additional image comparisons.

The [longer experiment](orbit.jl) uses a unit sheet, seven x cells,
eight markers per cell and a step of 1/1024. One marker per transverse
site carries the charge at x = 1. The other markers measure the force.
The largest physical displacement remains below half a cell, so the
NGP source stays fixed. The oracle integrates the constant acceleration
at each node and compares the circular position, longitudinal velocity,
electric field and projected Gauss residual. Both restart forms reload
into a three-marker destination and repeat the next step.

After three warm steps and one transfer capture, each of four windows
contains 64 synchronized steps. The logs report host and device
allocations, the pool high-water marks, live bytes after collection
and elapsed times. Earlier services can still contribute to a pool
high-water mark. Each run also times setup, diagnostics, writing and
loading both restart formats after warming each service. These timings
depend on concurrent CPU and GPU use.

On CUDA.jl 6.6.0 the two sizes had 3,584 and 14,336 markers.
The 160 checks passed with zero background and with a background
of `1/eps(T)`. Each step downloaded 84 bytes in Float32 or 96 bytes
in Float64 across four copies. CUPTI recorded no uploads or internal
copies. At step 260, the largest field error was 2.34 × 10⁻⁸ in
Float32 and 1.12 × 10⁻¹⁶ in Float64.
The [6.4.1 profiles](profile641.txt) also passed 160 checks, with
80 and 88 bytes downloaded, respectively. After each 64-step window,
the largest measured range in live device storage was 144 bytes across
the four samples of a single problem. At these sizes the resident
arrays and the temporary work of the two-scalar reduction fit in the
observed 32 MiB pool reservation.

The table gives the median elapsed microseconds per step from four
64-step windows. Each entry uses a separate run on a shared host and
device. Ordinary runs have zero background. The large background
is `1/eps(T)`. The [original 6.6.0 profiles](reference6.txt)
passed all 80 ordinary checks. The original step downloaded 76 bytes
in Float32 and 80 in Float64 across the same four copies. The measured
ordinary step took longer in each updated 6.6.0 sample. Contention
and compilation state were uncontrolled. These data cannot isolate
the cost of the extra reduction component.

| Precision | Markers | Original 6.6.0 | Ordinary 6.6.0 | Large 6.6.0 | Ordinary 6.4.1 | Large 6.4.1 |
|---|---:|---:|---:|---:|---:|---:|
| Float32 | 3,584 | 643.27 | 665.93 | 706.96 | 682.63 | 722.70 |
| Float32 | 14,336 | 621.00 | 711.17 | 739.14 | 831.15 | 758.79 |
| Float64 | 3,584 | 642.86 | 753.95 | 754.06 | 788.60 | 777.67 |
| Float64 | 14,336 | 642.17 | 835.94 | 617.92 | 862.48 | 973.72 |

The [primitive probe](lowering.jl) records PTX tokens for the public
D3 deposition, gather, gathered Boris step and wrap of 257 particles.
The copy-only trace on 6.6.0 measured a single 24-byte status download
and no upload per call. The ordinary unit conversion returned one byte.
The range experiment includes exceptional unit conversions, for which
the API allows exact host arithmetic. The PTX token counts describe
compiler output and do not prove every branch executes in every call.
The Float32 wrap contained four `rcp.approx.ftz.f32` tokens. A
follow-up on 6.4.1 compared the represented positive and negative
images with exact rational reduction. All 32,158 Float32 and 32,242
Float64 images agreed, including subnormal inputs and intervals
around the normal boundary. This is a sampled range check.

## Commands

Use the appropriate CUDA project for each revision. Point `controls`,
`reversal` and `orbit` at these sources when running the original revision.
Use a fresh directory for the writer and retain it for the reader.
Run `observe` on the original solver and omit it to check the updated solver.

```sh
julia --startup-file=no --threads=1 --heap-size-hint=1G "$controls" probe
julia --startup-file=no --threads=1 --heap-size-hint=1G "$controls" write "$history"
julia --startup-file=no --threads=1 --heap-size-hint=1G "$controls" read "$history"
julia --startup-file=no --threads=1 --heap-size-hint=1G "$reversal" observe
julia --startup-file=no --threads=1 --heap-size-hint=1G "$reversal"
julia --startup-file=no --threads=1 --heap-size-hint=1G test/runtests.jl device/cuda_electrostatic.jl device/cuda_electrostatic_work.jl
julia --startup-file=no --threads=1 --heap-size-hint=1G "$orbit" ordinary
julia --startup-file=no --threads=1 --heap-size-hint=1G "$orbit"
julia --startup-file=no --threads=1 --heap-size-hint=1G benchmark/measurements/cuda_null_modes_2026_12_28/lowering.jl
julia --startup-file=no --threads=1 --heap-size-hint=1G test/runtests.jl device/cuda_coupling device/cuda_electrostatic device/cuda_primitives device/cuda_motion device/cuda_transfer_tree
```
