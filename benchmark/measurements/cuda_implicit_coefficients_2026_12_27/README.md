# Reusing coefficients for a periodic implicit Yee step

Julia 1.13.5, one thread, Windows, RTX PRO 4000 Blackwell. The
candidate uses `6ff77d1d` with a change to the [CUDA implicit
solver](../../../ext/cuda_implicit_yee_em/evolution.jl). Its fixed
policy and checkpoint format are unchanged. A loaded solver derives
the reference Courant number from the saved configuration.

All interval-dependent coefficients are linear in h. For the same
interval, reuse the existing rounded values. A binary change of h
scales a rounded coefficient exactly provided the original and new
values are strictly inside the normal range. At the lower boundary
an adjacent value can have different spacing. That case, a change of
significand and any failed scale check use the original exact rational
calculation. Zero kicks from neutral markers stay zero. The solver
also checks the half electric factor and, for increasing intervals,
the smallest transverse inverse.

## Accuracy and range

The [isolated probe](factors.jl) used 120 random configurations with
four species. For shifts −950, −7, −1, 0, 2, 8 and 480 it compared
the binary change and the two adjacent intervals with 256-bit
arithmetic. [All 5,040 checks](ciy1coeff.txt) passed. The
[host tests](../../../test/device/cuda_host.jl) include neutral
markers, the lower normal boundary and rejection of an unrepresentable
inverse. The combined host and physical device selection passed
4,425 tests on [6.4.1](ciy1dev641.txt) and [6.6.0](ciy1dev6.txt).
It includes the wave, orbit, fixed charge and restart tests.

## Coefficient cost

For each row the probe alternated the exact and candidate paths over
11 repetitions of 1,024 calls. Entries give the median per call,
before → after. The nonbinary step is 3/16.

| Populations | Interval | Time (ns) | Host bytes |
| ---: | --- | ---: | ---: |
| 1 | Reference 1/8 | 5714 → 9 | 4336 → 0 |
| 1 | Half 1/16 | 4463 → 14 | 4336 → 0 |
| 1 | Nonbinary | 5367 → 5194 | 4336 → 4336 |
| 4 | Reference 1/8 | 8090 → 4 | 7392 → 0 |
| 4 | Half 1/16 | 7097 → 21 | 7392 → 0 |
| 4 | Nonbinary | 9056 → 8928 | 7368 → 7368 |

## Full charged wave

The [original](ciy1cost0.txt) and [candidate](ciy1cost1.txt) each
passed all 300 checks with CUDA.jl 6.4.1. The
[wave driver](../../../benchmark/cuda_implicit_wave.jl) checks the
field and particle phase and saved endpoints. The grid has 16 markers
per cell. Each value is the median of the four run medians after
warmup, with 15 synchronized steps per run and the policy order
reversed on alternate runs.

| Cells | Policy | Step (ms) | Host bytes | Device bytes |
| ---: | --- | ---: | ---: | ---: |
| 256 | Fixed | 7.571 → 8.213 | 276648 → 276648 | 232 → 232 |
| 256 | Variable, h = 1/8 | 7.950 → 8.106 | 281704 → 277416 | 232 → 232 |
| 256 | Alternating | 8.883 → 8.085 | 281704 → 281704 | 232 → 232 |
| 4096 | Fixed | 10.964 → 10.975 | 365384 → 365384 | 2536 → 2536 |
| 4096 | Variable, h = 1/8 | 11.264 → 10.682 | 370440 → 366152 | 2536 → 2536 |
| 4096 | Alternating | 11.668 → 11.447 | 370440 → 370440 | 2536 → 2536 |

The variable run at h = 1/8 saved 4,288 host bytes per step. In each
alternating run eight of the measured steps use 3/16 and seven use
1/16. Pooling just the 28 short steps gives median allocations of
256904 → 252552 and 345288 → 340952 bytes. On the 32 long steps the
medians stayed at 306568 and 395640 bytes. Peak process memory
including compilation was 1745 → 1789 MiB. Other work ran concurrently.
The timings vary even in the unchanged fixed solver, so no overall
speed improvement is established.

## Reproduction

From the checkout root, use a project with this checkout and the selected
CUDA.jl release. Run the last command separately on the parent and
candidate. The first command measures the host computation only.

```text
julia --startup-file=no -t1 benchmark/measurements/cuda_implicit_coefficients_2026_12_27/factors.jl
julia --startup-file=no -t1 test/runtests.jl device/cuda_host.jl device/cuda_implicit_yee_em device/cuda_implicit_fixed_charge device/cuda_implicit_origin
julia --startup-file=no -t1 benchmark/cuda_implicit_wave.jl --interval-cost
```
