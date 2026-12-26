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

The end-to-end cost gate remains open. Process peak including
compilation rose from 1.801 to 1.892 GB. Setup and service allocations
increased, and archive writing was slower, especially for the small
mesh. Device live bytes include pooled allocations and earlier
workloads. They do not measure the instantaneous high-water mark.
Repetition on an otherwise idle system and other shapes, grid sizes
and closures are still needed.

[Baseline samples and trace](../benchmark/measurements/cuda_hybrid_2026_12_26/baseline.txt)
and [candidate samples and trace](../benchmark/measurements/cuda_hybrid_2026_12_26/candidate.txt)
include CUDA versions, compilation warmups, allocations and process
peaks. The recorded Windows trace includes an escaped carriage return
on some labels. The driver now trims it before aggregation.
