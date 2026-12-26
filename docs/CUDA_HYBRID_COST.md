# Periodic CUDA hybrid cost on the NVIDIA workstation

## Comparison

The [driver](../benchmark/cuda_hybrid.jl) times the public D1 Float64
isothermal CIC solver. It uses one lattice species, unit cell size, a
smooth transverse magnetic field, a fixed 1/128 step, no resistivity and
one RK4 interval. Each run warms both restart paths and the solver.
It measures 15 successive synchronized steps after priming, then compares
full saved states after service calls and checks max divergence ≤ 10⁻¹⁰.
The summary uses medians of those 15 samples and the last three warm
samples for each service. Times are in milliseconds.

Run with `HPIC_CUDA_TRACE=1` in the same environment as
`tools/cuda_tests.jl 6.4.1`. Use the same driver in both trees, including
the unchanged lattice helper from `test/device/support/cuda_hybrid.jl`.
The baseline is `aa867f5c`, the first revision that compiled deposition
on this device. The candidate is the staged Cartesian hybrid extension
with grouped Fourier status checks, direct reads of the opening
particles and a sorted storage check. Both used the same isolated
checkout of the original CPU sources. The process started with two
Julia threads and one OpenBLAS thread. The machine was shared.

| Cells | Markers | Build | Setup | Step | Host B/step | Diagnostics | Save | Load | Archive | Resume |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 256 | Baseline | 8.411 | 14.442 | 247,975 | 2.499 | 21.223 | 6.162 | 67.657 | 6.754 |
| 64 | 256 | Candidate | 5.847 | 10.756 | 235,687 | 1.621 | 21.309 | 3.523 | 85.375 | 4.094 |
| 4096 | 65,536 | Baseline | 21.722 | 16.585 | 332,311 | 7.141 | 30.784 | 17.914 | 100.730 | 31.508 |
| 4096 | 65,536 | Candidate | 12.561 | 13.427 | 319,815 | 6.533 | 29.160 | 9.025 | 101.063 | 18.152 |

Median step time fell by 25.5% and 19.0%. The larger run advanced
4.88 million markers per second including the field solve. At step 16
the reported total energies agreed in both runs at 8.101166268994719
and 518.4713760414562 respectively. Both runs reported zero divergence.
Scatter order may vary. Equality of these totals alone cannot establish
trajectory accuracy. See the [independent checks](CUDA_HYBRID.md#tests).

## Transfer counts

CUPTI recorded a separate step after the timing loop. The number of
device-to-host transfers fell from 153 to 97 at both sizes. These were
46 eight-byte scalars plus 107 or 51 three-word status records, for
2,936 or 1,592 bytes. There was one eight-byte host-to-device transfer
in each trace. The candidate copied three magnetic arrays on device.
The baseline copied sixteen field and four particle arrays. At the
larger size this reduced device-to-device traffic from 2,621,440
to 98,304 bytes. Total recorded device activities were 534 and 405
on the small mesh, 580 and 451 on the larger mesh. The first failing
status stays latched until the end of a derivative. Kernels in that
sequence address fixed buffers independently of the field values.

In the original pair the process peak including
compilation rose from 1.801 to 1.892 GB. Setup and service allocations
increased, and archive writing was slower, especially for the small
mesh. Device live bytes include pooled allocations and earlier
workloads. They do not measure the instantaneous high-water mark.
The paired run below adds a pool measurement.

[Baseline samples and trace](../benchmark/measurements/cuda_hybrid_2026_12_26/baseline.txt)
and [candidate samples and trace](../benchmark/measurements/cuda_hybrid_2026_12_26/candidate.txt)
include CUDA versions, compilation warmups, allocations and process
peaks. The recorded Windows trace includes an escaped carriage return
on some labels. The driver now trims it before aggregation.

## Matched trajectory and peak device pool use

In a second comparison the same driver used `CUDA.@timed` and reset
the CUDA memory pool high-water counters before every call. Run
`benchmark/cuda_hybrid.jl write DIRECTORY` against the earlier project
and `benchmark/cuda_hybrid.jl read DIRECTORY` against the new one, with
`HPIC_CUDA_TRACE=1` and an unused directory. This leaves a separate
reference file per size. Both processes used Julia 1.13.5, CUDA.jl 6.4.1,
cuFFT 12.4 and CUPTI 2026.3.1. The [older process](../benchmark/measurements/cuda_hybrid_2026_12_26/pool-old.txt)
ran the solver at `aa867f5c`. The [newer process](../benchmark/measurements/cuda_hybrid_2026_12_26/pool-new.txt)
ran the Cartesian extension with the stricter clock check. The
isothermal run has neither interspecies drag nor source events.

The two revisions had to match every marker ID, tag and weight, the
clock and velocity phase, the density floor count and the schema.
For every field, position and velocity component the absolute difference
after 16 steps had to be at most 2 × 10⁻¹⁰. The largest differences
were zero and 2.65 × 10⁻¹⁷, respectively. Both runs passed the same
restart and divergence checks as the original comparison.

| Cells | Build | Setup ms | Step ms | Host B/step | Diagnostics ms | Save ms | Load ms | Archive ms | Resume ms |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | Earlier | 8.952 | 12.433 | 247,975 | 2.246 | 19.392 | 6.715 | 66.550 | 7.045 |
| 64 | Newer | 3.348 | 9.668 | 235,431 | 1.149 | 12.244 | 2.657 | 67.266 | 3.134 |
| 4096 | Earlier | 19.966 | 18.805 | 332,359 | 6.076 | 19.433 | 14.176 | 76.837 | 24.597 |
| 4096 | Newer | 10.844 | 13.944 | 320,183 | 7.087 | 20.103 | 9.813 | 77.644 | 17.962 |

Median full-step time fell by 22.2% and 25.9%. Each trace repeated
the original transfer counts. CUDA allocations per step remained at
368 and 8,336 bytes. The largest used-pool readings across the 15
steps fell from 804,144 to 765,744 bytes and from 129,932,656 to
117,325,904 bytes. These include earlier allocations still awaiting
collection. Pool reservations remained at 32 and 128 MiB. The counters
exclude other memory used by the driver and libraries.

Full process peaks including compilation were 1.799 and 1.781 GB in
this pair. Their ordering reversed between pairs. Setup and service
host allocations remained higher in the new revision. Archive writes
took longer, as did the larger diagnostic and raw save. These shared
machine runs establish the step and transfer measurements. They do
not establish an improvement in peak process memory or every service.

## Alternating comparison protocol

The [paired driver](../benchmark/cuda_hybrid_pairs.jl) starts separate
Julia processes for `aa867f5c` and the current package. Supply project
directories with the same CUDA.jl 6.4.1, dependencies and compiler.
Run outside MPI with one Julia and one BLAS thread and reserve the
GPU for this experiment. Preserve all logs including failed profiles.

```sh
julia --startup-file=no benchmark/cuda_hybrid_pairs.jl BEFORE AFTER
```

The scope is the original D1 Float64 isothermal path. At 64 and
4,096 cells use 256 and 65,536 unit-charge markers respectively.
The CIC case uses one species. TSC adds a second species with
charge 2, mass 5, number density 1/4 and one more than a quarter
of the primary marker count, and an empty third species. Each
profile uses the smooth magnetic wave above. Both steppers use
the same velocity phase and dt. Compare all physical arrays after
129 and 641 steps at the existing 2 × 10⁻¹⁰ absolute limit, and
require identical IDs, tags, charges, masses, weights and clocks.

The screen covers 16 alternating pairs of eight complete steps. The
baseline also runs 16 identical-work and 16 doubled-work pairs on
independent, equally advanced copies of each profile. For both the
ratio of medians and the median of paired ratios the identical control
must be in [2/3, 1.5] and doubled work above 1.5. The full-step target
is below 1 for both ratios. For setup and each service the ceiling
remains 1.5 across eight alternating pairs. Record compilation and
host and device allocation separately. Include every sample.

After timing, advance another 512 steps in eight blocks, record
throughput, running pool peaks and live bytes before and after
collection. Measure CUPTI kernel and copy durations and group
transfers by direction and byte count in a separate step. Every
transfer over the host interface must fit a scalar or a three-word
status record. A sustained increase in live memory after collection
or a failed timing control leaves resource qualification open.
This protocol is specific to the first periodic solver. Broader
closure, precision, geometry and failure costs have separate gates.

The first paired attempt (`05fbd9ea` versus `aa867f5c`) reached
129 steps with identical fields and particles on the small CIC problem.
The older Boris range check rejected a later drift during the 512-step
extension. The driver records that specific failure against the parent,
finishes independent profiles when possible and still returns failure.
It also evolves a separate serial `HybridStepper` from the initial
condition for all 641 steps. This comparison has the same state and
clock limits. It cannot replace a missing parent comparison.

## Four profiles against the historical parent

[All samples](../benchmark/measurements/cuda_hybrid_2026_12_26/paired-641.txt)
for `5aa280e4` versus `aa867f5c` are from the RTX PRO 4000 with
CUDA.jl 6.4.1 and Julia 1.13.5. The GPU ran these profiles alone.
Other CPU jobs were active. Times are median milliseconds per step,
dividing each eight-step batch by eight. The last column counts
particles advanced per second in the separate 512-step run.

| Cells and loading | Before | After | Ratio of medians | Median paired ratio | Particles/s |
|---|---:|---:|---:|---:|---:|
| 64 CIC | 11.408 | 8.635 | 0.757 | 0.777 | 30,651 |
| 64 TSC mixture | 19.633 | 10.561 | 0.538 | 0.556 | 31,167 |
| 4096 CIC | 16.615 | 12.334 | 0.742 | 0.722 | 5,526,635 |
| 4096 TSC mixture | 20.016 | 14.072 | 0.703 | 0.671 | 6,203,792 |

All 36 timing screens passed. Across both statistics the largest
setup or service ratio was 1.052. One early 64-cell control included
23.7 ms of compilation and is retained. Device-to-host transactions
fell from 153 to 97 for CIC and 192 to 125 for TSC. Each copied 8 or
24 bytes. The one host-to-device transfer copied 8 bytes. After
collection the candidate's live pool bytes matched the opening count
on each problem. The largest reservation was 416 MiB.

The overall run failed. Both small parent simulations stopped at
the Boris range check after 343 and 520 steps. All four comparisons
at 129 steps were within 1.14 × 10⁻¹³. At 641 steps the two large
comparisons and all four comparisons against serial were within
4.55 × 10⁻¹³. The missing endpoints in the historical run remain
failed comparisons.

### Separate comparison with identical motion checks

To isolate the cost of movement and synchronization from the change in
admissible trajectories, repeat the full protocol with only the Euler
and Boris certificates backported to an isolated copy of `aa867f5c`.
Copy `ext/cuda_hybrid/motion_accuracy.jl` from `eaf62533` and include
it immediately after the kernels. Use that revision's fallback call in
`_ch_euler_stage!` and call
`_ch_boris_admission(st, w, w.v, hk, st.factors[s], kick, scales)`
in the original step. Keep the parent copies, launch sequence, original
batch limits, coordinate bound and all benchmark thresholds. Use the
same driver, candidate and problem sizes as the historical experiment.

The [matched run](../benchmark/measurements/cuda_hybrid_2026_12_26/paired-motion-641.txt)
passed all 36 timing screens. Each pair of endpoints and each serial
comparison agreed within 4.55 × 10⁻¹³, including both 641-step
trajectories that the original parent could not finish.

| Loading | Before ms/step | After ms/step | Ratio of medians | Median paired ratio | Host bytes/step before → after | Device bytes/step on both |
|---|---:|---:|---:|---:|---:|---:|
| 64 CIC | 11.272 | 7.772 | 0.689 | 0.684 | 248,170 → 235,586 | 368 |
| 64 TSC mixture | 20.211 | 10.531 | 0.521 | 0.527 | 321,637 → 308,965 | 440 |
| 4096 CIC | 15.435 | 11.753 | 0.761 | 0.775 | 332,515 → 320,183 | 8,336 |
| 4096 TSC mixture | 19.011 | 13.735 | 0.722 | 0.711 | 422,771 → 410,345 | 9,992 |

Median step times fell by 23.9–47.9%. Across both statistics, the
largest setup or service ratio was 1.049. A small CIC identical-work
sample included 24.4 ms of compilation. All step pairs recorded zero
compilation time. Each worker recovered its starting live pool count
after collection in all four 512-step runs. The largest such count
was 18,350,300 bytes. This experiment measures one device and one
closure. Repeating the measurement after a change to the solver,
compiler, backend or hardware is necessary for a new performance claim.

## Adjoint work in the timed solver

The [D1 physical work checks](../test/device/cuda_primitives.jl) use
the specialized gather, deposit and charge-normalization kernels.
They sum CIC and TSC images independently on two and seven nodes with
spacing 5/4. The two-node TSC stencil revisits the same node. A second
population has twice the unit charge, and a third is empty. With 0, 1,
255, 256, 257 or 513 primary particles, each deposited charge and flux
is compared with the independent spline sum. For each component, the
grid integral of the deposited charge flux times the field equals the
particle sum of charge times weight, velocity and gathered field to
within 64 machine epsilons times the larger of one and the unsigned
particle sum. This is an instantaneous work identity. It implies no
exact energy balance for an entire leapfrog step. All 432 new checks
passed on both CUDA versions as part of 1,524 primitive checks.

## Repeat after the unprimed restart correction

The [repeat at 2514ad4a](../benchmark/measurements/cuda_hybrid_2026_12_26/paired-unprimed-641.txt)
used the same matched parent and driver. All 36 screens passed. No
sample reported compilation. The maximum service ratio was 1.029
rounded up. The largest endpoint discrepancy remained below
4.55 × 10⁻¹³. Every 512-step run recovered the initial live pool count
after collection.

| Loading | Before ms/step | After ms/step | Ratio of medians | Median paired ratio | Host bytes/step before → after | Device bytes/step on both |
|---|---:|---:|---:|---:|---:|---:|
| 64 CIC | 10.556 | 7.524 | 0.713 | 0.709 | 248,200 → 235,601 | 368 |
| 64 TSC mixture | 17.378 | 9.297 | 0.535 | 0.540 | 321,700 → 308,967 | 440 |
| 4096 CIC | 14.161 | 10.202 | 0.720 | 0.725 | 332,547 → 320,194 | 8,336 |
| 4096 TSC mixture | 19.979 | 12.812 | 0.641 | 0.630 | 422,833 → 410,349 | 9,992 |

On this repeat the median step savings were 28.0–46.5%. Both tables
compare a candidate with the same matched parent. They do not measure
the isolated cost of the restart correction.

## Cartesian heat and Fourier scaling

Set `HPIC_CUDA_CARTESIAN_PAIRS=1` for the
[paired driver](../benchmark/cuda_hybrid_pairs.jl). Both workers
used `8f048771` on the same RTX PRO 4000 with Julia 1.13.5 and
CUDA.jl 6.4.1. The second worker had one change to the solver.
It reduces the maximum magnitude across all Cartesian components in a
single pass. Every component still uses the same Fourier range guard.

Use two markers per cell and one field subcycle. The two Float64 runs
have transverse magnetic waves and a pressure gradient in y. The larger
Float32 runs translate a uniform plasma in a constant guide field at
speed 1/64. They exercise the same code and deliberately use dyadic
positions and velocities so the original 2 × 10⁻¹⁰ absolute gate applies
to all four cases. For evolving Float32 waves see the separate
[pressure checks](CUDA_CARTESIAN_HYBRID.md#spectral-heat-transport).

| Grid, precision, shape, conductivity | Median ms before → after | Median paired ratio | Host B/step before → after | Device B/step before → after | Scalar reads before → after |
|---|---:|---:|---:|---:|---:|
| 8×8 Float64 CIC tensor | 10.086 → 9.057 | 0.892 | 366,431 → 347,681 | 456 → 264 | 57 → 33 |
| 8×4×4 Float64 TSC isotropic | 13.120 → 11.582 | 0.895 | 386,358 → 364,181 | 488 → 264 | 61 → 33 |
| 32×32 Float32 NGP isotropic | 13.617 → 11.640 | 0.870 | 449,783 → 388,790 | 716 → 428 | 57 → 33 |
| 16×8×8 Float32 CIC tensor | 12.788 → 11.896 | 0.894 | 421,399 → 399,218 | 340 → 228 | 61 → 33 |

All [36 timing screens](../benchmark/measurements/cuda_hybrid_2026_12_26/paired-heat-641.txt)
passed. The medians fell by 7.0–14.5% over 16 alternating pairs.
The largest service ratio was 1.396 for 32×32 setup, which increased
from 8.28 to 11.56 ms. Three control samples reported compilation.
All timed step pairs reported zero compilation. Every 512-step run
recovered its initial live bytes after collection. The largest live
count at these boundaries was 696,600 bytes. CUPTI showed 78 or 82
additional status transfers of 24 bytes per step in both workers.
The only host-to-device transfer was eight bytes. The eight grid copies
stayed on the device.

At steps 129 and 641 the two workers agreed on particles, fields and
opening pressure histories within 1.78 × 10⁻¹⁵. A serial Fourier
implementation also agreed with the final physical states to this
tolerance. Both Float32 equilibria agreed exactly. The machine was shared
with CPU jobs. Timings do not predict throughput on other cards.
