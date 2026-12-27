# Prescribed step lengths in the CUDA conducting cavity

Both physical runs passed 1,115 focused checks and 2,698 convergence
checks on an RTX PRO 4000 Blackwell. They also reproduced a
**short-wave instability of the explicit method** when the prescribed
sequence alternates two individually stable intervals. The implicit
midpoint response stayed bounded in the same experiment. The explicit
method still defaults to fixed intervals.

| CUDA.jl | [Focused tests](../../../test/device/cuda_pec_midpoint.jl) | [Convergence](../../cuda_pec_intervals.jl) | [Stability](../../cuda_pec_intervals_stability.jl) | Matched costs |
| --- | ---: | ---: | ---: | ---: |
| 6.4.1 | [1,115](vrmid641.txt) | [2,698](vrs641.txt) | [104](vrm641.txt) | [360](vrtime641.txt) |
| 6.6.0 | [1,115](vrmid6.txt) | [2,698](vrs6.txt) | [104](vrvac6.txt) | [360](vrtime6.txt) |

## Alternating intervals

Each pair uses half and then three halves of the mean duration. The
kinematic choices are classical and relativistic, always using physical
velocity slots. The number of synchronized fine steps is 1 or 2.

- In the capacitor, refine 4, 8, 16 and 32 macro steps to time 1/4.
  The reference integrates the uniform counterflow equations by RK4
  at 1,024 and 2,048 steps. The error is the largest absolute defect
  over every position, velocity and normal field. Boris and midpoint
  orders together range from 1.99727 to 2.00934. The largest final
  error is below 1.323 × 10⁻⁵. Each order must lie in (1.94, 2.06)
  and final errors must be below 2 × 10⁻⁵ for Boris and 4 × 10⁻⁵ for
  midpoint.
- The transverse test uses 8 or 16 cells, speed 2 and a line of length
  4. A positive and negative marker sit at each cell centre. A
  sinusoidal electric perturbation has peak 2⁻¹². The first level uses
  half as many steps as cells to time 1/2, then doubles three times.
  For spacing dx and cell count n the linearized squared frequency is
  `ω² = (4 sin(π/(2n))/dx)² + 2 cos²(π/(2n))`. Each macro interval h
  with s subcycles contributes phase `2s atan(ωh/(2s))`. The relative
  electric profile error against that discrete solution stayed below
  2.665 × 10⁻¹⁰ against a limit of 10⁻⁷. The fractional energy change
  stayed below 9.34 × 10⁻¹¹ against 5 × 10⁻⁹. Refinement toward the
  continuous-time mode gave orders 1.97318–1.99987 inside (1.94, 2.06).

## Why sub-CFL explicit steps can still grow

Set n = 16, dx = c = 1 and use an empty population. The initial
electric sine has mode number 15 and B starts at zero. For the
normalized mode let `z = 2h sin(15π/32)`. The explicit magnetic
half step, electric full step and closing magnetic half step act by

```text
[ 1−z²/2        z      ]
[ −z(1−z²/4)    1−z²/2 ]
```

The midpoint map instead rotates by `2 atan(z/2)`. Multiplying pairs
of matrices predicts the energy independently at twelve endpoints.
Both runtimes gave the following results at a common final time 16.5.

| Scheme | Repeated pair | Spectral radius of pair | Final / initial energy |
| --- | --- | ---: | ---: |
| Explicit | 11/16, 11/16 | 1 | 0.5326069944 |
| Explicit | 1/2, 7/8 | 1.6316377782 | 114,379.244018 |
| Midpoint | 11/16, 11/16 | 1 | 1.000000000000019 |
| Midpoint | 1/2, 7/8 | 1 | 1.000000000000061 |

The largest relative difference from the two-dimensional matrix
prediction was below 5.8 × 10⁻¹⁴. The instability is a property of
the explicit sequence. The 104 checks verify its detection and the
two controls. They do not qualify arbitrary schedules for long runs.

## Replay and clock

[CUDA.jl 6.4.1](vpw641.txt) and [6.6.0](vpw6.txt) each wrote four
states per schema for 9–16 in both raw and archive formats. Those
writers used the initial version with exact coefficient reconstruction.
The final readers on [6.6.0](vrload6.txt) and [6.4.1](vrr641.txt)
each passed 512 checks. Each reader took the other version's files,
matched the snapshot and then took the next prescribed interval.
Only the runtime provenance was replaced for comparison. A populated
destination with the wrong size had to refuse ordinary loading before
succeeding with `resize=true`.

An independent restart probe found that the initial bounds admitted
two earlier unit-CFL steps ending at 2, or two earlier three-subcycle
steps ending at 6 or at 8 times the smallest normal Float64. All six
replays under the explicit and midpoint solvers now refuse those
states. The focused tests check exact divisibility at the upper and
lower bounds and unchanged destinations on failure. Earlier trajectories
are unavailable beyond the saved opening. These are necessary clock
bounds and latest-step replay.

## Host cost and transfers

Each trial uses eight markers per cell per sign and relativistic
motion. Both policies take steps of 1/128. In variable mode the nominal
step is 1/64, so every call needs the coefficients of a shorter step.
Three warmups precede 27 synchronized samples. The table gives medians
over three trial medians, with order reversed in the second trial.
The initial [6.4.1](vpc641.txt) and [6.6.0](vpc6.txt) implementations
rebuilt rational coefficients. The final version uses exact binary
scaling for this factor of two and retains reconstruction on other
ratios or at a range or stability boundary.

| CUDA.jl | Cells | Scheme | Fixed µs | Rebuild µs | Scale µs | Rebuild host B | Scale host B |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 6.4.1 | 8 | Boris | 840.0 | 901.4 | 801.0 | 66,912 | 50,288 |
| 6.4.1 | 256 | Boris | 1,139.9 | 1,232.8 | 1,049.1 | 67,312 | 50,704 |
| 6.4.1 | 8 | Midpoint | 2,354.1 | 2,362.1 | 2,323.8 | 150,880 | 143,200 |
| 6.4.1 | 256 | Midpoint | 3,254.9 | 3,337.1 | 3,246.2 | 152,288 | 144,592 |
| 6.6.0 | 8 | Boris | 743.5 | 811.8 | 822.3 | 47,408 | 31,168 |
| 6.6.0 | 256 | Boris | 1,155.4 | 1,149.1 | 1,136.6 | 48,592 | 31,968 |
| 6.6.0 | 8 | Midpoint | 2,055.5 | 1,885.9 | 2,090.7 | 76,496 | 68,416 |
| 6.6.0 | 256 | Midpoint | 3,159.1 | 3,191.3 | 3,203.3 | 77,856 | 70,160 |

Scaling reduced the median host allocation in all eight comparisons.
Three times rose on 6.6.0. The shared workstation timings do not
establish a general speedup. The matched fixed and variable endpoints
were identical. CUPTI recorded 192 bytes in eight downloads for Boris
and 392 in eleven for midpoint, with no upload or device-to-device copy
in these cases. The timed device allocations were 24 B on 6.4.1 and
48 B on 6.6.0 for either policy.

## Reproduce

These measurements used Julia 1.13.5 with one thread, outside MPI,
scalar indexing disabled. The initial variant was built on `f8ec78e5`.
The final runs used `f1bcb09c` plus this change. Use CUDA projects A
and B with the two versions and this checkout. Repeat each direct run
under the other version and exchange the restart direction in a new
directory.

```text
julia --startup-file=no --threads=1 --project=A test/runtests.jl device/cuda_pec_midpoint
julia --startup-file=no --threads=1 --project=A benchmark/cuda_pec_intervals.jl
julia --startup-file=no --threads=1 --project=A benchmark/cuda_pec_intervals_stability.jl
julia --startup-file=no --threads=1 --project=A benchmark/cuda_pec_intervals.jl --cost
julia --startup-file=no --threads=1 --project=A benchmark/cuda_pec_intervals.jl write NEW_DIRECTORY
julia --startup-file=no --threads=1 --project=B benchmark/cuda_pec_intervals.jl read NEW_DIRECTORY
```
