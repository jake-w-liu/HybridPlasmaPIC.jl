# Public particle motion on the RTX PRO 4000 Blackwell

The tests and [measurement driver](../../cuda_motion.jl) used Julia
1.13.5, one CPU thread and one physical GPU on Windows with driver
596.36. Both CUDA.jl environments use the motion implementation in
this change over `bc20c2fa`. Scalar indexing was disabled. The device
was shared with other qualification runs. Timings include dispatch,
storage checks, kernels and synchronization, and can vary with load.

## Physics and storage checks

[CUDA.jl 6.4.1](cm2test.txt) and [CUDA.jl 6.6.0](cm2test6.txt)
passed 46,632 assertions each. Most are individual particle coordinates.
The [test](../../../test/device/cuda_motion.jl) uses a rational inverse
of the midpoint rotation to check the velocity. For each stored velocity
it rounds the exact midpoint and full coordinate once. It also checks
half-open boxes using exact rational residues at both extrema of each
precision. The first run passed 46,602 checks and had two failures.
A test used mixed integer and float bounds that did not dispatch to
the tuple API. Supplying homogeneous bounds exercises the intended
rejection of a width with a discarded low bit.

For both charge signs, a uniform magnetic field advances a helix through
two periodic seams. The initial velocity is staggered by half an interval.
At time two, the maximum error across wrapped positions and half-step
velocities fell as follows. The order requirement is 1.95–2.05 for
each adjacent pair. Both signs and both runtimes gave the same errors.

| Type | 16 steps | 32 steps | 64 steps | Orders |
| --- | ---: | ---: | ---: | --- |
| Float32 | 0.00296930 | 0.00072936 | 0.00017981 | 2.0254, 2.0202 |
| Float64 | 0.00296946 | 0.00072899 | 0.00018051 | 2.0262, 2.0138 |

## Cost of preserving the batch

The [CUDA.jl 6.4.1 run](cm2bench.txt) compares two ways of committing
the same wrapped positions. Both check device storage and compute the
same image. The reference writes one candidate per axis, checks status
and copies the three candidates back. The public method checks every
image, then recomputes it only after the first kernel accepts the batch.
The 15 samples rotate call order after three warm-ups. Restoring identical
inputs and checking results are outside the measured region.

| Type | Markers | Staged median, µs | Two passes, µs | Staged device allocation, bytes | Two passes, bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Float32 | 4,096 | 177.6 | 150.6 | 49,176 | 24 |
| Float32 | 262,144 | 424.9 | 233.2 | 3,145,752 | 24 |
| Float64 | 4,096 | 429.7 | 301.3 | 98,328 | 24 |
| Float64 | 262,144 | 3,763.9 | 2,507.2 | 6,291,480 | 24 |

The [summary](summary.csv) includes min and max times and median host
allocation. Host allocation rose slightly on the two-pass wrap. Timing
ranges overlap for three of the four comparisons. The copy-only CUPTI
trace measured one 24-byte download and zero uploads per call. Staging
added exactly three particle vectors of device copies. Both Boris pushes
and the midpoint variant also used 24 device bytes with zero device copies.
All 256 measurement assertions passed. The [coupling comparison](cm2coupling.txt)
passed 60 further checks using the shared profiler helper.

Reproduce from a Julia project resolving this checkout and CUDA.

```sh
julia --startup-file=no -t1 --heap-size-hint=900M test/runtests.jl device/cuda_motion
julia --startup-file=no -t1 --heap-size-hint=900M benchmark/cuda_motion.jl
julia --startup-file=no -t1 --heap-size-hint=900M benchmark/cuda_coupling.jl
```
