# Small intervals passed to a Boris push

For a stationary Float32 marker with `q/m = 2^75`, `Ex = 2^75` and
zero magnetic field, the velocity increment at `dt = ±2^-151` is
`±1/2`. Both intervals are below the [admission limit](../../../docs/PARTICLE_KINEMATICS_RANGE_PLAN.md).
They round to signed zero in Float32. The Float64 predecessor of the
limit rounds up to the first admitted Float32 value.

In the [original run](before.txt), the CPU and CUDA uniform and
gathered pushes accepted all three intervals. Both tiny steps left
the velocity at zero. The gathered push overwrote a midpoint buffer
initialized to 123. A true signed zero should still write the opening
position there.

With the [guard in place](after.txt), both backends reject the three
invalid intervals without changing the velocity or midpoint. The
gathered calls at `-0.0` still publish the opening position. The
[CPU tests](../../../test/particles/boris.jl) include both signs,
the exact boundary, its two Float64 neighbors and an exact rational
just below the boundary.

The [CUDA tests](../../../test/device/cuda_motion.jl) also check the
normal-or-zero requirement for uniform fields. A stationary marker
with `q/m = 2^75`, `Ex = 2^-151` and `dt = 2^40` would drift by 16
if the field were retained. It rounds to zero in Float32, so the
call must reject it. At `Ex = 2^-126` the same step is representable
and the tests require exactly `vx = 2^-11` and `x = 2^29`.

## Cost and numerical checks

The [driver](probe.jl) measures complete public pushes of 3D cold
particles in a constant electric field. It uses three warm-ups and 15
samples, alternating the two call orders. The gathered call includes
midpoint publication. The CUDA calls include synchronization. After 18
steps all velocity, position and midpoint components must equal the
closed-form solution of the staggered update. The inputs and all
intermediates are dyadic. Each measured CPU call must allocate zero
bytes and each CUDA call must allocate just 24 device bytes.

Both timing runs used the same frozen source based on `f1bcb09c` with
an unrelated draft of the CUDA PEC time checks. The second run adds
the interval guard in `src/particles/boris.jl`, the CUDA field check in
`ext/cuda_motion.jl` and the Metal call sites. The machine ran Julia
1.13.5 with one thread on Windows 11, an Intel Core Ultra 7 265K and
one RTX PRO 4000 Blackwell with driver 596.36 and CUDA.jl 6.4.1.
The GPU was shared. No speedup is inferred from this comparison.

Both runs passed all 432 resource and trajectory assertions. At
262,144 markers the per-call medians were as follows. The last
column is the same for the original and checked runs.

| Backend | Precision | Push | Original, µs | Checked, µs | Host bytes |
| --- | --- | --- | ---: | ---: | ---: |
| CPU | Float32 | Uniform | 6,416.5 | 6,599.8 | 0 |
| CPU | Float32 | Gathered | 5,323.5 | 5,277.6 | 0 |
| CPU | Float64 | Uniform | 7,578.6 | 7,255.7 | 0 |
| CPU | Float64 | Gathered | 6,198.8 | 5,856.4 | 0 |
| CUDA | Float32 | Uniform | 367.7 | 373.5 | 10,464 |
| CUDA | Float32 | Gathered | 322.2 | 390.6 | 27,072 |
| CUDA | Float64 | Uniform | 1,925.2 | 1,858.5 | 10,624 |
| CUDA | Float64 | Gathered | 2,382.7 | 2,120.9 | 27,072 |

The [summary](summary.csv) includes both population sizes and timing
ranges. The largest median increase was 21% for the gathered Float32
CUDA call above. Its original samples span 157.2–1,642.6 µs and the
checked samples span 143.4–440.2 µs. Isolated hardware and interleaved
builds would be needed to attribute a timing change to the guard.

## Regression tests

The [CUDA.jl 6.4.1 run](tests641.txt) used default bounds checks.
The [CUDA.jl 6.6.0 run](tests660.txt) forced bounds checks on.
Both passed 55,334 assertions covering CPU Boris motion and accuracy,
CUDA motion and coupling, and host-side CUDA model checks. The test
records omit the local source path. Metal hardware was unavailable
on Windows.

## Reproduction

Use a Julia project that resolves the desired source and CUDA.jl.
The tests also load MPI.jl. Run from the checkout root outside MPI.

```sh
julia --startup-file=no --threads=1 --gcthreads=1 --heap-size-hint=768M benchmark/measurements/boris_narrowing_2026_12_27/probe.jl
julia --startup-file=no --threads=1 --gcthreads=1 --heap-size-hint=768M test/runtests.jl particles/boris device/cuda_motion device/cuda_coupling device/cuda_host.jl
julia --startup-file=no --threads=1 --gcthreads=1 --heap-size-hint=900M --check-bounds=yes test/runtests.jl particles/boris device/cuda_motion device/cuda_coupling device/cuda_host.jl
```
