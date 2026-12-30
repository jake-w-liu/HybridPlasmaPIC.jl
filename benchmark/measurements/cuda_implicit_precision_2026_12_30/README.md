# CUDA implicit electromagnetic arithmetic and data transfers

## Finite large transverse velocities

For a neutral tracer, a zero-weight particle or two canceling
populations, a finite transverse velocity can survive the entire
step unchanged. Even the initial iterate used to overflow at
`(v + v)/2` for Float64 magnitudes above half the maximum value.
This produced six category 8 errors on [CUDA.jl 6.4.1](r841prior641.txt)
and [6.6.0](r841prior6.txt). The repeated tests include one and
three substeps, with exact restart and continuation.

If adding finite inputs overflows, their halves are exact. Add
those halves for the drift. Use that same mean for kinetic work
when its unhalved sum would overflow. Equal velocities or zero
weight give zero kinetic change. The [independent calculation](large_oracle.py)
checks [2,006 overflowing sums](r857large_oracle.txt) and a
nonzero change of 0x1.0000000000001p973. The production work
kernel must reproduce that change in its signed integer digits.

Using the revised [particle kernel](../../../ext/cuda_implicit_em/particles.jl),
the two registered files passed 3,150 assertions each on
[6.4.1](r841after641.txt) and [6.6.0](r841after6.txt). The tests
ran outside MPI on one RTX PRO 4000 Blackwell, driver 596.36,
with Julia 1.13.5, one compute thread and one BLAS thread.
Use a project with the package developed at the desired revision
and the corresponding CUDA release.

```
python -B benchmark/measurements/cuda_implicit_precision_2026_12_30/large_oracle.py
julia --startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes test/runtests.jl device/cuda_implicit_em_large.jl device/cuda_implicit_em.jl
```

## Closing work transfers

The closing work buffer contains 90 signed digits in each of five
channels. During the Maxwell derivative kernel a 45-bit mask marks
pairs of digits containing any nonzero word. These bits share the
otherwise idle error index on success. A failing work kernel keeps
its error index. Rechecking fields preserves the first mask. The host
reads the contiguous span covering every occupied pair, or none for
a zero mask. The same signed digit weights recover each exact sum.

The [resource driver](resources.jl) checks all five results against
an independently downloaded full buffer outside profiling and timing.
Each run checks the analytic mode or tracer motion and requires no
GPU allocation in 15 warm step samples. It compares the complete
physical snapshot at step 20 and the next step after separate
raw and archive restores, excluding runtime metadata. The following
CUPTI byte counts include both directions and exclude device copies.
Both releases gave the same amounts and kernel counts.

| Case | Before B | After B | Work B after | Kernels |
| --- | ---: | ---: | ---: | ---: |
| 9³ oscillator Float32, one substep | 3896 | 456 | 160 | 93 |
| 9³ oscillator Float32, four | 4544 | 1104 | 160 | 306 |
| 9³ oscillator Float64, one | 4040 | 600 | 160 | 121 |
| 9³ oscillator Float64, four | 4904 | 1544 | 240 | 376 |
| 17³ stationary charges, two, both types | 3968 | 368 | 0 | 102 |
| 17³ vacuum wave Float32, two | 3968 | 528 | 160 | 92 |
| 17³ vacuum wave Float64, two | 3968 | 768 | 400 | 92 |

Traffic fell by 68.5% to 90.7%. Timing varied in both directions.
For example the Float64 single-substep median rose from 2.84 to
3.32 ms on CUDA.jl 6.4.1. The same release's four-substep median
fell from 9.84 to 9.25 ms. These runs shared the workstation.

| CUDA.jl | Full buffer | Occupied span | Publication, large velocity and pair files |
| --- | ---: | ---: | ---: |
| 6.4.1 | [220](r842save641.txt) | [260](r842check641.txt) | [2,083](r842publication641.txt) |
| 6.6.0 | [220](r842save6.txt) | [260](r842check6.txt) | [2,083](r842publication6.txt) |

Use the same GPU project and flags above with `-O2` for the driver.
Run `resources.jl save <directory> all short` on the full-buffer
source including the large-velocity fix, then
`resources.jl check <directory> all short` on the revised source.
Use a separate new directory for each release. Run
`python -B mask_oracle.py` to [verify](r857mask_oracle.txt)
5,250 sparse and seven empty arrays independently.

## Stationary charge and free drift

A population of fixed charges with a neutral tracer and an empty
mobile species used to accept nonzero raw current or a changed work
receipt at the live boundary. These two changes are impossible for
this configuration. The boundary now checks both currents, opening
density and all four work terms due to moving charges. Each solve
copies the validated density and clears its raw current. The field
solve and the particle and inventory checks still run. A mobile
charged tracer with zero weight still goes through deposition.

The [regression](../../../test/device/cuda_implicit_em_static.jl)
checks the moving tracer, all three current components, a work edit
and a subsequent raw restart for one and three substeps.

| CUDA.jl | Before | After | Passive resource checks |
| --- | ---: | ---: | ---: |
| 6.4.1 | [72 failures of 92](r844before641.txt) | [92 passed](r844after641.txt) | [132 passed](r844passive641.txt) |
| 6.6.0 | [72 failures of 92](r844before6.txt) | [92 passed](r844after6.txt) | [132 passed](r844passive6.txt) |

Use the same saved references as above with
`resources.jl check <directory> passive short`. Profiling on both
releases gave these per-step kernel counts on 17³ cells with two
substeps. Each row retained the same traffic, zero warm device
allocations, full work comparison and exact next-step replay.

| Case | Earlier | Revised | CUDA.jl 6.4.1 median ms | CUDA.jl 6.6.0 median ms |
| --- | ---: | ---: | ---: | ---: |
| Stationary Float32 | 102 | 82 | 3.330 → 2.354 | 3.926 → 17.596 |
| Wave Float32 | 92 | 74 | 2.337 → 2.092 | 2.304 → 11.340 |
| Stationary Float64 | 102 | 88 | 3.141 → 3.224 | 2.650 → 2.199 |
| Wave Float64 | 92 | 81 | 2.573 → 2.241 | 4.905 → 1.662 |

The slow Float32 samples on 6.6.0 preclude a general speedup claim.

## Squaring the represented light speed

In a three-point periodic direction with a single conjugate pair,
the derivative at a node is the difference of its neighbors times
the represented wave number divided by √3. This gives an independent
high-precision Ampère check for two fields with zero initial electric
field. Both used the unchanged tolerance 64ε = 1.42108547 × 10⁻¹⁴.

The [vacuum case](vacuum.jl) uses a 3 by 3 grid with different axis
lengths and a transverse magnetic pulse. At amplitude 2⁷⁰ the defect
using the rounded square was 1.09032 × 10⁻¹⁴. The defect using both
represented speed factors was 4.01887 × 10⁻¹⁴. Even the nearest
Float64 endpoint misses tolerance. At amplitude 2⁶⁸ the smaller
defect passes both checks. The [charged case](probe.jl) balances a
current against the same derivative on a line. For c = 1.108
rounding the square first gave 4.20525 × 10⁻¹⁷, while retaining the
product error gave 3.03778 × 10⁻¹⁴. The previous solver accepted
both large defects. The revised solver refuses both and preserves
the opening state.

Run each driver with `before` on the old source and `after` on
the revised source. A successful before run reproduces the false
acceptance. The [Decimal scan](c2_oracle.py) independently
[enumerates examples](r857c2_oracle.txt) for the charged case.
The correction uses fused multiply-add to recover the tail of
the speed square. It keeps the old residual receipt when both bounds
pass, for exact replay. A separate five-point regression fixes the
represented FFT derivative directly.

| CUDA.jl | Vacuum before and after | Charged before and after | Pair, FFT and stationary files |
| --- | --- | --- | ---: |
| 6.4.1 | [accepted](r853c2_vacuum641.txt) → [14 checks](r854c2vac641.txt) | [accepted](r853c2_probe641.txt) → [rejected](r868probe641.txt) | [371](r854c2test641.txt) |
| 6.6.0 | [accepted](r853c2_vacuum6.txt) → [14 checks](r854c2vac6.txt) | [accepted](r853c2_probe6.txt) → [rejected](r868probe6.txt) | [371](r854c2test6.txt) |
