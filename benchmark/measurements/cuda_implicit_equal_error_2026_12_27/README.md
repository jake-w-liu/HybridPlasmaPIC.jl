# A common error budget for two resident Yee solvers

[compare.jl](compare.jl) measures time to a physical error tolerance
on the same grid. It compares explicit Boris and Yee with the implicit
midpoint solver. Both use one node-centred PCS electron per cell, unit
background charge, zero initial velocity and magnetic field, and the
[circularly polarized electric wave](../../../docs/CUDA_IMPLICIT_YEE_EM.md#charged-transverse-waves)
of amplitude 1/8. The domain length is 8, light speed 2, plasma
frequency 1 and final time 1.

## Resolution selection

Let K = 2 sin(k Δx/2)/Δx, S = (2 + cos(k Δx))/3, k = π/4 and
ω² = 4K² + S². In units of the initial electric amplitude, let a be
the time integral of the electric amplitude. The magnetic and velocity
amplitudes are K a and −S a. The velocity and gathered magnetic field
remain parallel, so there is no longitudinal motion. For h = 1/m,
write x = h ω/2. After m steps the synchronized solutions are

| Method | Phase θ | Electric | a |
| --- | --- | --- | --- |
| Explicit | 2m asin(x) | cos(θ) | √(1−x²) sin(θ)/ω |
| Implicit | 2m atan(x) | cos(θ) | sin(θ)/ω |
| Continuous in time | ω | cos(ω) | sin(ω)/ω |

The explicit factor √(1−x²) comes from multiplying a half kick of a,
the full update of E by −hω² a, and a second half kick of a.
The continuum comparison replaces K by k and S by one. Before
observing the GPU results the script selects the smallest power
of two with phase error below 0.002 radians and all three normalized
amplitude errors below 0.002 against **both** continuous references.
The explicit solver also requires h c/Δx < 1. Doubling h breaks
a bound in each row. The search does not optimize over intermediate
step counts.

## Method and controls

The two original trials on [6.4.1](match1cost641.txt) and
[6.6.0](match1cost6.txt) stopped at the population-wide Boris bound
on 64 cells. That policy still rejects this load. The
[particle certificate](../../../docs/CUDA_YEE_ELECTROMAGNETIC.md#per-particle-boris-certificate)
checks the native expression separately at each marker.

[certificate.jl](certificate.jl) computes the exact Rodrigues rotation
from the original charge, mass, fields, velocity and interval by rational
arithmetic. Integer comparisons find the binade of the exact Euclidean
scale. The first trial admitted 13,257 of 16,384 markers on both
[6.4.1](pb1cert641.txt) and [6.6.0](pb1cert6.txt). Every admitted
component matched the ordinary native evaluation bit for bit and
satisfied both the computed error radius and the four-ulp limit.
The test rejected all 2,048 cases with overflowing rotation squares.

A separate last-binade test found a gap in that initial certificate.
Starting a transverse component at floatmax and adding 2⁹⁶⁹ twice
can leave its stored value unchanged. The exact result lies on the
first overflowing midpoint, although the error fits inside four ulps.
The final implementation requires each error radius to lie strictly
inside the remaining distance to that midpoint. The
[public regression](../../../test/device/support/cuda_yee_certificate.jl)
covers the predecessor, tie and a value above the tie for both
signs, with zero and positive statistical weights.

The initial full-step comparison at `0544cd63` plus the first
certificate passed 212 checks on [6.4.1](match2cost641.txt) and
[6.6.0](match2cost6.txt). These include initialization and seven
warm runs per method and mesh. Runs used Julia 1.13.5, Windows,
one Julia thread, one OpenBLAS thread, scalar indexing disabled and
one physical RTX PRO 4000 Blackwell outside MPI. The [initial](pb1dev641.txt)
[public tests](pb1dev6.txt) passed 990 assertions per runtime.

## Complete evolutions to t = 1

For the final comparison we used `caf61763` plus the particle
certificate and finite-endpoint check. The standalone rational
comparison again admitted 13,257 cases without a bound or native
evaluation mismatch on [6.4.1](pb2cert641.txt) and [6.6.0](pb2cert6.txt).
Public step and replay tests passed 1,014 checks on
[6.4.1](pb2dev641.txt) and [6.6.0](pb2dev6.txt). The initial field
and restart suite passed 1,080 checks on [6.4.1](pb2origin641.txt)
and [6.6.0](pb2origin6.txt).

Each [6.4.1](pb2cost641.txt) and [6.6.0](pb2cost6.txt) run passed
212 checks. After warming each method on each mesh, we alternated
which solver ran first in seven pairs. Setup includes initialization.
The solve columns cover all public steps through the final time.
Both measurements use `CUDA.@timed`. The final snapshot and diagnostics
fall outside both measurements. Times and total Julia and GPU bytes
allocated during the solve are medians across the seven pairs.

| CUDA.jl | Cells | Method | Steps | Field trials | Setup ms | Solve ms | Host B | Device B |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 6.4.1 | 64 | explicit | 32 | 32 | 2.79 | 37.95 | 1,734,144 | 1,024 |
| 6.4.1 | 64 | implicit | 32 | 128 | 3.17 | 109.09 | 5,833,392 | 2,816 |
| 6.4.1 | 1,024 | explicit | 512 | 512 | 2.53 | 620.91 | 31,596,720 | 49,152 |
| 6.4.1 | 1,024 | implicit | 32 | 128 | 2.61 | 126.11 | 7,109,120 | 8,448 |
| 6.6.0 | 64 | explicit | 32 | 32 | 2.40 | 29.81 | 1,203,920 | 2,048 |
| 6.6.0 | 64 | implicit | 32 | 128 | 2.85 | 94.15 | 2,425,680 | 5,632 |
| 6.6.0 | 1,024 | explicit | 512 | 512 | 1.69 | 594.88 | 19,509,968 | 32,768 |
| 6.6.0 | 1,024 | implicit | 32 | 128 | 2.67 | 115.19 | 2,581,328 | 529,920 |

At 64 cells both methods used Courant number 0.5. The explicit
method was 2.87–3.16 times faster. At 1,024 cells the explicit
Courant limit forced a much smaller step. The implicit solve at
Courant number 8 was 4.92–5.16 times faster. It took four field and
particle trials per step. Its direct periodic Fourier solve needs no
Krylov iteration or preconditioner. Device allocation rose sharply for
the larger implicit solve on 6.6.0. These are cumulative allocations,
not a peak memory measurement.

The largest normalized continuum amplitude errors in the explicit
and implicit runs were 0.0010841 and 0.0018376 on 64 cells. At 1,024
cells they were 0.00000424 and 0.00050831. The explicit method was
more accurate at both resolutions. The common tolerance only determines
which step count qualifies. Both methods also matched their respective
discrete solutions within 10⁻¹⁰ and kept the Gauss and continuity
errors below 10⁻¹¹. These timings apply to one periodic transverse mode
with a fixed loading. They do not predict nonlinear iteration counts,
cost at a different accuracy goal or scaling over multiple devices.

## Comparing raw constraint errors

An independent review caught a difference in diagnostic conventions.
In the original files the explicit Gauss error removes the mean charge,
and its continuity error has density units. The implicit solver reports
normalized cell-integrated residuals for both equations. Comparing those
columns directly can greatly overstate differences.

The revised [comparison](compare.jl) retains the native tests and
computes both physical defects from the same stored operands using
exact rational arithmetic. It takes the maximum absolute value over
the ring after the last interval. With the backward difference D
without division by Δx, the two equations in density units are

```text
G = D Ex / Δx − ρ
C = ρ − ρ_previous + D Ix / Δx
```

No mean is removed. The additional measurements at `1291924a`
passed 244 checks per version, including every original gate.
The table shows maxima over the warmup and seven timed runs of
each solver. The timed section still excludes these diagnostics.

| CUDA.jl | Cells | Explicit G | Implicit G | Explicit C | Implicit C |
| --- | ---: | ---: | ---: | ---: | ---: |
| [6.4.1](yxcommon641.txt) | 64 | 8.33e-17 | 8.34e-17 | 4.36e-21 | 9.68e-21 |
| 6.4.1 | 1,024 | 8.33e-17 | 8.33e-17 | 0 | 2.62e-18 |
| [6.6.0](yxcommon6.txt) | 64 | 8.65e-17 | 8.34e-17 | 1.95e-19 | 9.68e-21 |
| 6.6.0 | 1,024 | 8.52e-17 | 8.33e-17 | 6.67e-21 | 2.62e-18 |

## Cost of the Boris check

[batches.jl](batches.jl) compares the two explicit policies on a
different load admitted by both. It starts a uniform oscillator
with transverse velocity 5/8 on 1,024 cells. The step is 1/128.
After three warmups we alternated the order over 24 timed steps
and recorded the transfers of step 28. The computed velocity agreed
exactly with the discrete formula and the maximum electric error was
2.78 × 10⁻¹⁷. Each run passed 27 checks. The first implementation
also passed on [6.4.1](pb1batch641.txt) and [6.6.0](pb1batch6.txt).

| CUDA.jl | Markers per cell | Batch μs | Particle μs | Batch host B | Particle host B | Batch GPU B | Particle GPU B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [6.4.1](pb2batch641.txt) | 1 | 2,436.8 | 1,508.2 | 95,632 | 61,552 | 288 | 96 |
| 6.4.1 | 16 | 3,083.9 | 1,852.6 | 95,632 | 61,712 | 1,568 | 96 |
| 6.4.1 | 128 | 3,232.1 | 2,747.2 | 95,664 | 61,744 | 9,120 | 96 |
| [6.6.0](pb2batch6.txt) | 1 | 2,407.4 | 1,465.1 | 51,168 | 37,984 | 192 | 64 |
| 6.6.0 | 16 | 2,728.3 | 1,630.6 | 54,976 | 37,984 | 640 | 64 |
| 6.6.0 | 128 | 3,003.5 | 2,526.0 | 55,352 | 38,784 | 4,224 | 64 |

The batch method downloaded 480 bytes in 28 transfers per step.
The particle method downloaded 320 bytes in 16 transfers. Each
uploaded one 8-byte scalar. The latter additionally copied one
coordinate per marker within the device for replay. It replaced
80 bytes of persistent scratch per marker with two 8-byte position
buffers, saving 8 MiB at 128 markers per cell.

## Reproduction

From this directory with the checkout and desired CUDA.jl version
in the active project, run each script in a fresh process outside MPI.

```text
julia --startup-file=no --threads=1 certificate.jl
julia --startup-file=no --threads=1 compare.jl
julia --startup-file=no --threads=1 batches.jl
```
