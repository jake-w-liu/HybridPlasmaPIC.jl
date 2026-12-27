# Local response in the implicit CUDA Yee iteration

The cold magnetized plasma benchmark took two trials per step with
the new predictor. Plain Picard took six or eighteen at the same
step size and nonlinear tolerance. The two methods solve the same
equations. The preconditioner only changes the next trial.

## Independent reference

[plasma.jl](plasma.jl) uses 1,024 cells of width one and one unit-weight electron
with zero longitudinal velocity on each node. A uniform positive background
balances the charge. Write the transverse components as complex numbers,
with E(0) = 1/4 − i/8 and v(0) = 1/16 + i/4. In a constant axial field
b the spatially uniform response satisfies

```text
E' = v
v' = −E + i b v
λ± = (b ± √(b² + 4))/2 .
```

Each mode evolves with electric amplitude exp(iλt) and velocity iλ
times that amplitude. Resolve the initial data into the two modes.
The discrete midpoint reference replaces λ by 2 atan(hλ/2)/h.
The spatially uniform solution has no magnetic variation or
longitudinal drift. It isolates the temporal error from interpolation,
particle noise and grid dispersion.

At b = 0.25 the two successive orders in both variables over 16, 32
and 64 intervals ranged from 1.9991 to 1.9999. At b = 8 they ranged
from 1.9579 to 1.9896. Both are inside the original 1.8–2.2 window.
All runs finish at time one. At h = 1/16, tightening Picard's relative
tolerance from 10⁻⁷ to 10⁻¹³ took the following numbers of complete
Maxwell and particle trials. Absolute tolerance stayed at 10⁻¹³.

| Relative tolerance | b = 0.25 | b = 8 | Maximum velocity error at b = 8 against discrete reference |
| --- | ---: | ---: | ---: |
| 10⁻⁷ | 64 | 192 | 5.32e-7 |
| 10⁻⁹ | 80 | 240 | 8.31e-9 |
| 10⁻¹¹ | 96 | 288 | 1.30e-10 |
| 10⁻¹³ | 112 | 336 | 2.03e-12 |

## Paired timing

The experiment used Julia 1.13.5 on Windows, one thread, one physical
NVIDIA RTX PRO 4000 Blackwell outside MPI, and disabled scalar indexing.
Other workloads were present. Each measurement initializes the solver
and times all sixteen public steps separately from initialization and
diagnostics. After a warmup the order alternates over seven pairs.
The following medians use `1291924a` plus the local response changes.
Each runtime passed 280 checks, including the original equation tolerances,
fixed longitudinal coordinates, energy, Gauss and continuity.

| CUDA.jl | b | Picard ms | Response ms | Picard host B | Response host B | Device B for either |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [6.4.1](ir2plasma641.txt) | 0.25 | 81.92 | 53.20 | 4,356,000 | 2,755,248 | 4,224 |
| 6.4.1 | 8 | 157.79 | 47.50 | 9,164,928 | 2,755,120 | 4,224 |
| [6.6.0](ir2plasma6.txt) | 0.25 | 67.25 | 47.63 | 1,524,880 | 1,050,112 | 264,960 |
| 6.6.0 | 8 | 138.07 | 44.15 | 2,960,048 | 1,046,576 | 264,960 |

These are cumulative allocations from `CUDA.@timed` during evolution.
The logs include setup times and process peak memory. The formula
uses registers inside the residual kernel. It adds no persistent particle
or grid arrays and needs no separate data transfer. It omits the effects of an orbit change
on the gathered fields. The exact local model here is a favorable case.

## Physical and persistence controls

The [public tests](../../../test/device/support/cuda_implicit_response.jl)
passed 404 checks per version on [6.4.1](ir2focused641.txt) and
[6.6.0](ir2focused6.txt). The h = 4 case varies both signs of the
charge and magnetic field. It compares against the coupled two-variable
midpoint system, including a case with no magnetic field. Picard
exhausts four trials without publication. The preconditioned solve
accepts after two. An oblique field test compares a mass-normalized
rotation to an independent 3 × 3 solve for both velocity conventions.
With a grossly excessive response frequency a tiny update still fails
the unchanged Lorentz residual gate.

An [independent probe](clock_before.txt) found two failures in an
earlier version. The opening time at step two did not have to admit
the response coefficient. Also the product of a finite kick with a
finite field could overflow before scaling. Both have dedicated tests.
The local run harness originally lacked the empty-population fixture
and serialization import from the test file. The corrected harness
uses both definitions from the regular suite.

The first implementation on `867464c0` plus the new iteration
read all 24 original configurations from a
[6.4.1 writer](ir0write.txt) at `1291924a` using a
[6.6.0 reader](ir0read.txt). A second [writer](ir1write.txt)
and [reader](ir1read.txt) tested the 24 new configurations. Each
group covers both velocity laws, fixed and variable clocks, uniform
and nodal background, and three travel policies. A reader starts
with zero counts. Both formats restored the exact state and repeated
the next step, excluding the process runtime metadata.

## Endpoint cancellation

Two examples used to pass with zero rounded defect. A change of one
in the transverse electric field disappears between opposing terms
of magnitude 2⁵⁶. A product of 1 + 2⁻²⁷ and 2⁵⁴(1 − 2⁻²⁷) rounds
to 2⁵⁴ despite a difference of one. The
[regressions](../../../test/device/support/cuda_implicit_defects.jl)
also use smaller magnitudes near the acceptance limit. All four cases
reject and leave the opening unchanged with both iteration policies.

The additional check used the same machine, script and settings on
`1291924a` plus the response and cancellation changes. Each physical
runtime passed 280 circular-mode checks and 436 focused checks
([6.4.1](ir3focus641.txt), [6.6.0](ir3focus6.txt)).
The implicit Yee, turns, fixed charge and origin groups passed
2,364 assertions each ([6.4.1](ir3dev641.txt), [6.6.0](ir3dev6.txt)).
A CUDA.jl 6.6.0 reader continued each [original](ir3original.txt)
and [earlier response](ir3compat.txt) record. A new [6.4.1 writer](ir3write.txt)
and [6.6.0 reader](ir3read.txt) also matched in all 24 configurations.

| CUDA.jl | b | Picard ms | Response ms | Picard host B | Response host B | Device B for either |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [6.4.1](ir3plasma641.txt) | 0.25 | 85.19 | 50.14 | 4,362,928 | 2,757,296 | 4,224 |
| 6.4.1 | 8 | 155.30 | 54.12 | 9,183,376 | 2,757,200 | 4,224 |
| [6.6.0](ir3plasma6.txt) | 0.25 | 82.67 | 48.45 | 1,541,424 | 1,048,848 | 264,960 |
| 6.6.0 | 8 | 148.74 | 43.44 | 2,982,496 | 1,049,936 | 264,960 |

## Charge across species

[Two opposite populations](fixed.jl) carry weights 3 × 2⁵⁶ and
unit charge magnitudes at the eight grid nodes. Their symmetric PCS
deposits cancel exactly. With either population order, the [earlier
version](ir4before.txt) discarded a background of one and admitted
a nonneutral line. With alternating unit charges it produced zero
electric field. The [updated solver](ir4proof.txt) rejects the first
case and recovers Ex = ±1/2 in the second. Run the following from
the repository root in the physical CUDA environment.

```text
julia --startup-file=no -t1 benchmark/measurements/cuda_implicit_response_2026_12_27/fixed.jl
julia --startup-file=no -t1 benchmark/measurements/cuda_implicit_response_2026_12_27/arithmetic.jl
```

The [arithmetic test](arithmetic.jl) compares the device bounds for
Lorentz, Ampère and Faraday rows against exact rational arithmetic
on 2,048 sets of represented inputs. It also tests the floating-point
charge accumulator on 25 terms per row with binary exponents from
−320 through 320. Half the rows have 12 pairs of opposite terms.
For each runtime the accumulator certified 1,528 rows and refused
520. All admitted sums met the stated bound, and all 19,962 assertions
passed on [6.4.1](ir4exact641.txt) and [6.6.0](ir4exact6.txt).

The [device tests](../../../test/device/cuda_implicit_fixed_charge.jl)
include two widely separated weights, intervening and trailing empty
populations, a neutral step and damaged checkpoint rejection.
At `4485f25f` with this charge change the four device test groups passed
2,380 checks in each run ([6.4.1](ir4dev641.txt), [6.6.0](ir4dev6.txt)).
The reader also matched 96 checks for each of the earlier
[original](ir4original.txt) and [response](ir4response.txt) file sets.

### Retrying unresolved nodes

With six species, unit charge magnitudes and weights 3 × 2ᵏ at
k = 200, 140, 80 on both signs, the floating-point bounds at
[54e29700](ir5before.txt) rejected both backgrounds. In the
[retry run](ir5proof.txt) a uniform unit background failed neutrality
and alternating ±1 gave the exact profile and longitudinal field ±1/2.
Both species orders agreed. Run [scales.jl](scales.jl) from the root.

The [arithmetic test](arithmetic.jl) now also checks the retry.
It recovered all 520 unresolved rows with the nearest Float64 to
the rational reference evaluated at 1,024 bits. The other 1,528
retained their original bits. Both runs passed 22,011 checks on the
RTX PRO 4000 ([6.4.1](ir5exact641.txt), [6.6.0](ir5exact6.txt)).
The bins address cancellation between finite represented terms.
They cannot recover information lost in forming a term.

An [initial overflow test](ir5dev641.txt) used unit charge and
`floatmax()`. That product is finite and neutrality correctly failed.
The test now checks that outcome as well as overflow with double the
charge. Both [6.4.1](ir5bdev641.txt) and [6.6.0](ir5dev6.txt) passed
2,390 checks, including a retry across the 8,192-node tile boundary.
The [original](ir5original.txt) and [response](ir5response.txt)
readers each matched all 96 comparisons on 6.6.0.

On the same shared workstation the physical CUDA.jl 6.4.1 wave test
used Julia 1.13.5 with one thread and 16 particles per cell. Run
`julia --startup-file=no -t1 benchmark/cuda_implicit_wave.jl --cost`
from the root. Below are medians of 15 synchronized steps after three
warmups, with host allocation per step. Both runs used six iterations.

| Cells | [54e29700](ir5costa.txt) ms | [Retry](ir5costb.txt) ms | Host bytes before → after | Device bytes both |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 8.9829 | 8.7140 | 278,136 → 276,488 | 232 |
| 4,096 | 10.7337 | 11.3738 | 366,808 → 365,208 | 2,536 |

Batching the status reads across populations cut CUPTI downloads on
step 19 from 35 to 31 (1,048 to 888 bytes) at both sizes. Each step
uploaded eight bytes once. This wave stayed on the ordinary path.
Timing moved in opposite directions at the two sizes.

## Reproduction

Use fresh processes with this checkout and the desired CUDA.jl release
in the active project. Run from this directory except for the last
command, which runs from the repository root. For original files select
`1291924a` as the package in the writer environment while running this
same [script](continuation.jl). Use CUDA.jl 6.4.1 to write and 6.6.0
to read. Choose two new directories shared by the two processes.

```text
julia --startup-file=no --threads=1 plasma.jl
julia --startup-file=no --threads=1 continuation.jl write original OLD
julia --startup-file=no --threads=1 continuation.jl read original OLD
julia --startup-file=no --threads=1 continuation.jl write response NEW
julia --startup-file=no --threads=1 continuation.jl read response NEW
julia --startup-file=no --threads=1 test/runtests.jl device/cuda_implicit_yee_em.jl
```
