# Weak streaming response and the longitudinal projection

The updated solver completed 380 of 496 three-step histories, up
from 318. All previous completions survived. Of the remaining 116
histories, 30 failed the first linear check and 86 stopped during
the second line search. The wider comparison kept the same 74
refusals in 1,440 trials. The corrections remove 14 cases of
stationary response at two to six units of Float32 epsilon.

A separate homogeneous comparison traced a wrong kinetic energy sign
to the precision of stored velocities. Even a solver that returns
the nearest Float32 to every exact velocity has that error in this
example. The exact ledger exposes the discrepancy.

## Coupled correction

An interval can meet a normwise tolerance and still miss the
entire impulse of one component. For a streaming component compare
the residual at the new velocity with the residual of leaving the
old velocity fixed. An error as large as the whole impulse can
correspond to no motion, an overshoot or a reversal. Propose the
full kick with one rounding. A difference in sign between this
proposal and the native update retains the native direction. The
original residual, including the original Boris rule, remains the
acceptance test.

With the velocities held fixed, the vacuum Maxwell inverse corrects
the remaining rows. At a knot, a change of one spacing in a midpoint
velocity can change the slope sampled by the probe. If necessary the
solver can take a smaller velocity change toward the original trial.
The alternate must pass the forward linear test, the original
nonlinear and projected rows, the exact tie checks and the endpoint
constraints. All additional actions use the same budget.

On a Float32 periodic line with a nonzero opening axial field, a
large current can make the transform error alone comparable to the
allowed electric residual. When the step times the largest axial
current reaches 64 opening electric scales, the solver computes the
inverse derivative P on the represented wave numbers in Float64.
The means use exact sums and conversion to nearest Float64 independent
of the ambient precision of BigFloat. The nonconstant parts obey

    E₁ = mean(Etrial) + P(ρ₁)
    J  = mean(Jraw) + P(ρ₀ − ρ₁) / h.

A third column transforms the density difference independently.
Differencing the two represented longitudinal fields can choose
the other Float32 bracketing the computed current. Only in that case
does the projected current use that adjacent value. The trial mean
remains independent. With a zero opening field the ordinary projection
is retained.

The nearest representable axial Ampère target at fixed current can
itself fall outside the row tolerance. In this case a full first
line trial with zero rounded velocity defect may shift selected
nonzero-weight streaming velocities by one spacing to reduce the
mean current. Only kicks larger than twice that spacing qualify.
The branch requires three available actions and an alternate velocity
residual no larger than one epsilon. A failed alternate keeps the
original line trial. No tolerance or iteration budget increases.

## Histories and refusals

The [sweep](scan.jl) varies charge and mass scales, species splits,
cyclic permutation, both forcing policies, long drifts and the
following shorter intervals. It verifies equation and constraint
residuals, the exact work sum, action counts and rollback. An
exception classified as a refusal is never a successful step.

| Revision | First | Second | Third |
| --- | ---: | ---: | ---: |
| [Earlier solver](sw243control.txt) | 466 | 318 | 318 |
| [Kick and projection proposal](sw243wk.txt) | 466 | 312 | 312 |
| [Longitudinal correction](wk247split.txt) | 466 | 380 | 380 |
| [Corrected means and cached transforms](wk253split.txt) | 466 | 380 | 380 |

[Comparing history keys](compare.py) shows ten losses and four gains
in the first proposal. The corrected solver regained all ten and
added 62 successes over the earlier solver. The 18 explicit
[history controls](split.jl) progressed from [12](wk220prior.txt)
through [13](wk220new.txt) and [14](wk221split.txt) to [15](wk253named.txt)
successful second steps.

The [1,440 trials](../scan.jl) had 949 axial and 417 transverse
successes, 53 linear refusals and 21 backtrack limits. The earlier
[comparison](compare221.txt) counted 26 stationary transverse cases.
Twelve with a residual of 1.02e−9 epsilon remain. The full printed
rows of the [first correction](wk221scan.txt), [longitudinal revision](wk247scan.txt)
and [final run](wk253scan.txt) agree. Separately the [dense Fourier
controls](grids.jl) at 3, 5, 7, 9, 13 and 31 cells verified both
axial Ampère rows as exact rationals. The [two](wk251grid.txt)
[runs](wk253grid.txt) each passed 3,780 assertions. Of the
[192 histories](wk253grid.tsv), 138 completed all three intervals,
38 reached an unresolved line search, 12 reached the backtrack limit
and four exceeded the range of the linear tolerance.

## Storage error in kinetic energy

The [exact reference](oracle.jl) solves the homogeneous midpoint
equations as a rational block system including magnetic rotation.
The [storage test](quantization.jl) independently eliminates the
velocity unknowns in the zero-field opening and verifies every
component. It then rounds each exact closing velocity separately and
checks its two neighbors. The masses are 2¹⁷, 2²⁶ and 2²² and the
weights are 1, 1,024 and 1,024 per cell. The last two species have
opposite charges. The interval is 2.

| Kinetic change per cell | Exact midpoint | Nearest Float32 velocities |
| --- | ---: | ---: |
| Light species | −2.624279 | −2.624980 |
| Heavy positive | −2815.248208 | −255.999992 |
| Heavy negative | +2815.248888 | +2816.000641 |
| Sum | −2.623599 | +2557.375669 |

The [five and nine cell runs](wk253quant.txt) both returned exactly
those rounded Float32 endpoints, even though the measured work was
near −2.62372. With the same masses and weights in Float64, the
observed change was −2.62359854. The high contrast requires enough
precision to resolve the difference of the two large transfers.
The additional [three-plane test](wk253energy.txt) still shows
large Float32 errors and a Float64 linear refusal. No energy
conservation criterion follows from small velocity residuals alone.

## Transform reuse and resource cost

In a uniform three-cell control the first version converted an
exact mean through the current BigFloat precision. With eight bits
this changed 96.125 to 96.0 and caused a line-search refusal. The
[before](wk255247precision.txt) and [after](wk255253precision.txt)
runs cover seven precisions from 8 to 1,024 bits. The new branch
uses the direct IEEE conversion and retains the same outcome at
every precision. Plans and their three complex columns are local
to the solver and allocated only when the branch first executes.

The [workload](workload.jl) includes 676 attempts, 632 completions,
28 unresolved line searches and 16 linear refusals. The ordered
[observations](wk255253workload.tsv) with work, field and particle
state digests were byte identical before and after caching at
ordinary precision. The same driver measured 13 warmed complete
steps after two setup samples in each case. The table compares
the [uncached](wk255247workload.txt) and [cached](wk255253workload.txt)
versions. Time varied on the shared machine.

| Cells | Median µs before → after | Median allocated bytes before → after |
| ---: | ---: | ---: |
| 3 | 744 → 704 | 383308 → 377540 |
| 7 | 1121 → 1222 | 771620 → 762060 |
| 17 | 1742 → 1530 | 1302388 → 1286980 |
| 65 | 5875 → 5556 | 4688381 → 4636859 |

The wider response correction itself can cost additional evaluations.
In the [earlier](wk233prior.txt) and [later](wk253timing.txt)
three-cell study, the first shift at interval 12/256 changed from
a refusal to success. The second shift used two Newton updates
instead of one. The [intermediate proposal](wk233candidate.txt)
and [uncached control](wk247timing.txt) are retained.

## Reproduction

Run each driver with Julia 1.13.5, startup disabled, one Julia,
BLAS and FFTW thread, `-O1 --check-bounds=yes --heap-size-hint=1G`.
Use the same package environment as the serial tests. The control
predates this change and has the serial solver from `1893308b`.
The staged experiments were run from disposable copies. Use
`scan.jl` here for the 496 histories. Pass an output file to
`grids.jl`, `workload.jl` and the parent directory's `scan.jl`.
Run `python -B compare.py` to compare the recorded histories.
The [serial suite](wk253serial.txt) passed 1,230 assertions.
The [two](wk253impl2.txt), [four](wk253impl4.txt) and
[eight](wk253impl8.txt) rank runs of `mpi/pencil_implicit_empic`
passed 1,727, 3,251 and 6,299 assertions on one Windows host.
The vector correction also applies to pencils. The axial transform
specialization is limited to the serial Float32 line.

## Charge and current outside the representable range

A separate trial can temporarily deposit nonfinite charge or
current. The shared depositor raises an argument error. This used to
bypass recovery in the serial implicit solver. A three-node test
moves coincident clouds apart or carries one cloud twice around
the box. The initial residual now reports the charge or current
range failure and preserves the complete accepted state. A subsequent
stationary step succeeds.

In a one-node experiment a marker with weight
`floatmax(T) × (1 − 3√ε/8)` has speed one. A forward probe adds
√ε/2 to the midpoint speed and overflows the current. Halving the
probe makes the result finite. Both attempts count toward the
budget. The [serial tests](wk265serial.txt) passed 1,260 assertions
including these checks in both precisions. The
[two](wk265impl2.txt), [four](wk265impl4.txt) and [eight](wk265impl8.txt)
rank controls passed 1,727, 3,251 and 6,299 assertions.

The [496 histories](wk265split.txt), [18 direct controls](wk265named.txt)
and [timings](wk265timing.txt) used the same precision and solver
budgets. The full output rows of the [1,440-case sweep](wk265scan.txt),
[192-grid comparison](wk265grid.txt) and [676 attempts](wk265workload.txt)
matched the preceding revision byte for byte. The
[homogeneous](wk265quant.txt) and [nonuniform](wk265energy.txt)
controls still expose the storage limitations above.
