# Curl on prime transverse axes

The shifted 7 × 7 × 3 Float32 streams have a longitudinal electric
response. The curl of a component depending only on its own coordinate
is zero. A transverse FFT can turn a large repeated value into a
spurious magnetic update. In the [Linux failure at 85839656](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52309214900/job/161776462725)
a solve passed the normalized residual test with an unchanged axial
speed and zero closing charge density. The same tests passed on
[another runner](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52310204766).
The Windows experiment below reproduced sensitivity to FFT arithmetic
with **different** failure exits. It cannot establish which transform
the Linux runner used.

Use Julia 1.13.5, one BLAS thread and a test environment with FFTW and
this checkout. From this directory run
`julia --startup-file=no --threads=2,0 -O2 --project=ENV plans.jl`.
Each of three streams uses the standard plan and all six axis orders
for each of four FFTW policies. Measured plans may differ between
runs. The counts include repeated plans. A pass requires convergence,
the original tolerance and constraints, strictly negative kicks at
all markers, the signed closing field and nonzero charge separation.
The result tuple gives Newton and linear iterations, residual calls,
three defects, extrema of the kick and charge, and the last two
particle and charge checks combined.

| Same 75 cases | [Original](wk289before.txt) | [Axial subtraction](wk289after.txt) |
| --- | ---: | ---: |
| Successful steps | 63 | 75 |
| Linear residual refusals | 6 | 0 |
| Backtrack limit refusals | 6 | 0 |
| Largest magnetic defect of successful steps | 1.374e-5 or less | 2.434e-8 or less |
| Linear iterations on the same 63 successes | 1,466 | 1,165 |
| Residual calls on those 63 | 2,900 | 2,488 |

The original solver files match `85839656` and `759e3ed9`.
The failed assertion in the first log is intentional evidence.
The repair uses the projection routine's per-plane range guard and
exact subtractions on a scratch copy. It preserves the resolved
transverse variation and the field used in the particle gather.
These counts measure work, excluding the cost of the new scans.
No wall-clock improvement is inferred.

With one thread, bounds checking and `-O1`,
[the serial implicit EM and moment tests](wk288serial.txt) passed
1,290 assertions. The [split sweep](wk288split.txt) passed 10,036
checks with 380 of 496 final solves accepted. Its remaining nonlinear
and linear failures are still open. This is a CPU Fourier result.
