# Resident coupling and diagnostic controls

The physical runs use Julia 1.13.5 with one application thread, one BLAS
thread, CUDA.jl 6.4.1 or 6.6.0 and the RTX PRO 4000 Blackwell on Windows.
Run the retained drivers from the matching package root in a test
environment pointing to that checkout with CUDA and MPI installed.
The drivers check the selected device and that MPI stays uninitialized.

## CAM-CL guide field

A constant axial field of 2⁵² has exactly zero derivative. On five prime
lines the original D1 [diagnostic observations](guide-original.txt)
at `5fc74037` ranged from 4.00010 to 6.41182 before and after a step.
Both extrema of the field remained exactly 2⁵². The host FFT saw the
uniform offset. The corrected D1 diagnostic uses the same line reduction
as the Cartesian diagnostic. The energy still uses the original field.

[cam.jl](cam.jl) runs the registered interval tests and the
[prime-line replay](camreview.jl) at lengths 53, 103, 127, 257 and 317.
The reference magnetic energy is N × 2¹⁰³. Both implementations returned
exactly zero divergence, preserved the step number and reloaded identical
snapshots. The [6.4.1](r555cam641.txt) and [6.6.0](r555cam6.txt)
runs each passed 208 assertions on `c4ccdbaa` with the CAM-CL, axial
coordinate and weighted gather corrections applied.

```sh
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project="$CUDA_ENV" -O1 --check-bounds=yes --heap-size-hint=1G benchmark/measurements/cuda_explicit_cic_2026_12_29/weighted/cam.jl
```

## Open axial Hall coordinates

At a spacing of 2¹⁰⁰ the position 2⁻¹⁰⁰⁰ is positive but its Float64
cell fraction rounds to zero. A particle of weight 2⁹⁷⁰ contributes
2⁻²³⁰ to the second node after division by the cell width. A second
particle contributes the same amount. The [original solve](axial-original.txt)
published half the required density and reloaded it without complaint.

The [device test](../../../../test/device/cuda_models.jl) requires refusal
before initialization and at both checkpoint readers, with no change
to accepted state. The exact endpoint and a first normal fraction remain
valid. The coupled selection passed 5,402 assertions each on
[6.4.1](r555registered641.txt) and [6.6.0](r555registered6.txt) on the
same combined source as the guide-field tests. An earlier invocation
with the nonexistent selection `coupling/gather` stopped during test
selection. Only these corrected runs count.

```sh
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project="$CUDA_ENV" -O1 --check-bounds=yes --heap-size-hint=1G test/runtests.jl coupling/deposit coupling/shapes device/cuda_coupling device/cuda_electrostatic_replay device/cuda_models device/cuda_primitives
```

## Weighted samples and neutral markers

A nonzero field at a positive CIC weight can round to zero before
multiplication by q/m. With x = 2⁻⁵⁴⁰, E = 2⁻⁵⁵⁰/π, m = 2⁻⁵⁵⁰, q = 1
and unit interval, xE disappears but the half kick x/(2π) is normal.
Each component now records loss after the existing retry in the wider
type. A zero field, a zero shape factor and cancellation among retained
terms stay admissible. [range.jl](range.jl) exercises 54 cases across
opening, closing and normal conditions with 450 assertions. It covers
both precisions, D1 to D3, ordinary charge, signed charge and signed
charge with proper velocity. The failure cases check an unchanged
snapshot, zero-duration recovery, device context and stream.

The charge-aware treatment is necessary. A neutral marker drifts
without an electric kick or current work. A zero-weight **charged**
marker still probes the field. In the implicit solver both alternating
velocity buffers must receive the neutral velocity. Always copying the
velocity changed the sign of some stored zeros and two historical
reads failed in the first trial. The corrected predictor retains the
old signed-zero arithmetic when an opening component is negative zero.

Review 239 exercised the charged guard plus neutral corrections on the
`c4ccdbaa` device sources. [6.4.1](a239final641.txt) passed 338 assertions
and [6.6.0](a239final6.txt) passed 2,630 with a larger adjacent selection.
Both loaded all four 6.4.1 historical checkpoints. The whole snapshot
includes CUDA.jl and cuFFT.jl version strings, so the raw cross-version
equality diagnostic in the second log was false. A successful load
itself checks the previous interval against the receiving runtime.

## Waves and cost of the guard

[run.jl](run.jl) combines the charged cases with [paired.jl](paired.jl)
and [physics.jl](physics.jl). On both [6.4.1](r555probe641.txt) and
[6.6.0](r555probe6.txt), the initial guard on `c4ccdbaa` passed 474
coupling and timing checks and 1,548 physics checks. The signed CGL
waves had observed orders 1.988–2.002 for the magnetic field and
2.013–2.054 for velocity. Mixed Nyquist diffusion gave 4.215–5.038.
The smooth wave tests exercise restart in both formats.

The initial guard increased median paired D3 PCS time by factors of
1.279 and 1.327 in Float32, and 1.278 and 1.364 in Float64. Results
were identical for the normal inputs. Each of the eight comparisons per
release used 65,537 markers and 33 alternating pairs of 16 launches
per kernel. There were zero reported device allocations for every timed
batch. Host bytes refer to batches. Latencies on this shared system
include synchronization. [verify.py](verify.py) reproduces the
[ratios and convergence orders](summary.txt).

Set HPIC_GATHER_BASE to a checkout of `a4704b93` for the comparison
to the earlier kernel. The driver loads its gather functions into a
private module alongside the updated kernel.

```sh
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project="$CUDA_ENV" -O1 --check-bounds=yes --heap-size-hint=1G benchmark/measurements/cuda_explicit_cic_2026_12_29/weighted/run.jl
```

## Float32 field and weights

A product of up to four nonzero Float32 factors has magnitude at
least 2⁻⁵⁹⁶. When all three field components and all represented
weights are Float32, the Float64 product cannot round to zero in
D1–D3. This lets the compiler remove the intermediate loss flags.
The final conversion still has its own check. Residual coordinates
can yield Float64 weights and retain the general checks.

The second set of 33 alternating pairs compares the fully checked
kernel to this specialization on the `b5d2fd6c` device source with the
preceding coupling changes, including neutral electrostatics. Use the
same run command with HPIC_GATHER_BASE set to `ce7f431a` for the
checked gather. The measurements used the initial guard before the
neutral implicit change. Both [6.4.1](r570profile641.txt) and
[6.6.0](r570profile6.txt) again passed 2,022 assertions each with
identical physics observations and zero measured device allocations.

| CUDA.jl | D3 shape | Initial guard µs | Specialized µs | Median paired ratio | Registers |
| --- | --- | ---: | ---: | ---: | ---: |
| 6.4.1 | CIC | 113.08 | 94.96 | 0.839 | 64 to 56 |
| 6.4.1 | PCS | 576.24 | 423.70 | 0.735 | 64 to 56 |
| 6.6.0 | CIC | 93.91 | 88.65 | 0.945 | 72 to 64 |
| 6.6.0 | PCS | 675.17 | 539.23 | 0.799 | 72 to 64 |

Ratios are medians of within-pair ratios. The two latency columns are
medians over each side separately. Float64 paired ratios were 0.990
to 1.005. The cost of the general Float64 check remains.

## Historical neutral marker continuations

[history.jl](history.jl) writes both formats from each older environment,
then reads **both sets** from each corrected environment. The older solver
is the one in the first guarded comparison before the neutral change.
The updated device sources match `2c799854`. Each set has 16 states,
covering both precisions, positive and negative zero, both beam directions
and fixed and variable intervals.

| CUDA.jl | Earlier writer | Updated reader | Files continued by the reader |
| --- | --- | --- | ---: |
| 6.4.1 | [128 checks](r587write641.txt) | [288 checks](r588read641.txt) | 64 |
| 6.6.0 | [128 checks](r588write6.txt) | [288 checks](r588read6.txt) | 64 |

We initially requested a different duration on a fixed clock. The
solver correctly rejected it. Both fixed-clock controls now require
that rejection and compare the complete state before continuing.
Another initial check compared the 6.4.1 snapshot on 6.6.0 including
both dependency versions. It failed on the version fields. Each reader
now verifies the complete **same-version** next snapshot and separately
checks the other writer's entire entry and next snapshots with its
expected CUDA.jl and cuFFT.jl versions. Every load and subsequent step
must match the local uninterrupted result exactly, including the signs
of zeros and the full local runtime record. The readers passed in both
directions.

Run the Julia command above with `history.jl` and the arguments
`write DIR641` on the older 6.4.1 solver and `write DIR6` on the
older 6.6.0 solver. Both directories must be new. Use `read DIR641 DIR6`
and `read DIR6 DIR641` on the respective updated solvers.

Two overlapping registered selections also passed outside MPI.

* The Float32 optimization and neutral electrostatic build passed
  16,330 assertions in eleven files per release on [6.4.1](r570tests641.txt)
  and [6.6.0](r570tests6.txt). Use `test/runtests.jl device/cuda_slab device/cuda_electrostatic_cartesian device/cuda_primitives device/cuda_electrostatic_replay device/cuda_models device/cuda_camcl_limits device/cuda_coupling coupling/shapes coupling/deposit`.
* The integrated implicit neutral and slab changes passed 16,877
  assertions across nine files per release on [6.4.1](r580tests641.txt)
  and [6.6.0](r580tests6.txt). Use `test/runtests.jl device/cuda_implicit_em device/cuda_electrostatic_cartesian device/cuda_electrostatic_replay device/cuda_primitives`.
