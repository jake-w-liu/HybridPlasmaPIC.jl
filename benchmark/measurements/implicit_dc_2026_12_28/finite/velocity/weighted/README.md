# Spectral corrections for large particle weights

At a CIC knot, changing only the field part of a GMRES direction can
change the usual finite difference length. The rounded velocity of the
midpoint then changes even when the proposed velocity update stays the
same. With weights of several thousand, the charge displacement from
one velocity spacing can exceed the field tolerance.

[The bounded probe](../../../../../../docs/IMPLICIT_EM.md) tests a
whole scaled correction at unit length when both the roundoff and
truncation estimates permit it. On a fallback Boris probe outside
this range, the target change in velocity is larger, subject to the
same cap on total displacement. The nonlinear residual, factor of two
linear test, final physical checks and iteration limits are unchanged.

## Paired controls

The [streaming populations](setup.jl) occupy three planes with weights
W, 1, W. Positive mobile particles start at speeds 1, 1 and −1 along the
plane normal. The neutralizing species is fixed. Over an interval of six
the ballistic trajectories would complete two turns. The particle mass
is 4096 W. The tolerance is 128 eps with zero relative term.

| Trials | Serial before | Serial after | Two ranks before | Two ranks after |
| --- | ---: | ---: | ---: | ---: |
| W = 4096, three axes and all shifts | [14/18](a1-0.txt) | [18/18](b1-0.txt) | [14/18](a2-0.txt) | [18/18](b2-0.txt) |
| Restricted linear budgets | [18/42](a1-limits-0.txt) | [22/42](b1-limits-0.txt) | [18/42](a2-limits-0.txt) | [22/42](b2-limits-0.txt) |

The restricted trials cover W = 128, 256 and 4096, two precisions
and linear limits of 1, 3, 4, 5, 6, 8 and 12 with no probe shrinking.
In each execution mode the four recovered cases are Float32, W = 4096
at limits of 5, 6, 8 and 12. The remaining twenty refusals retain
the opening clock and report. Two-rank counts refer to global solves.
Both rank records are included.

## Reproduction

Copy the Julia drivers to a disposable directory. From the checkout
root use Julia 1.13.5 with MPI.jl, PencilArrays, PencilFFTs and FFTW
in the active project. Use one OpenBLAS thread. Run [baseline.jl](baseline.jl)
with one and two processes on the original revision `9a30e0d0`
and again after the probe change. Use a1, a2 for the original files
and b1, b2 for the revised files. The one-process driver calls the
serial solver and the two-process driver uses CPU pencils.

```
mpiexec -n 1 julia --startup-file=no --project --threads=1,0 -O1 --heap-size-hint=1G --check-bounds=yes DIR/baseline.jl a1
mpiexec -n 2 julia --startup-file=no --project --threads=1,0 -O1 --heap-size-hint=1G --check-bounds=yes DIR/baseline.jl a2
```

## Rejected trials and the larger sweep

A subsequent diagnostic change records the residual of each completed
probe or rejected line trial and counts a halving only when it happens.
[The failure checks](failure.jl) independently reevaluate each reported
state. The old finite trials had infinite errors, and an exhausted
zero-halving budget reported one halving. The [serial](wt182stress1.txt)
and [two-rank](wt182stress2.txt) runs now reproduce the finite component
errors and report zero halvings in those cases. The changes to diagnostics
preserved all 42 restricted outcomes in each mode.

[weights.jl](weights.jl) sweeps powers of two from 32 to 65,536 in
Float32 and Float64 on 3³ grids. The rectangular grids have lengths
3, 5 and 5 with the streaming direction along the short axis. The
serial sweep covers all orientations. The two-rank run uses the third
axis, both decompositions and exponents 5, 6, 7, 8, 12, 14 and 16.
Both rectangular sets include both forcing policies with probe shrinking
disabled. The solver accepted 216 cube and 432 rectangular steps in
serial, and 216 cube and 168 rectangular steps on two ranks.

[Direct three-plane inversion](measure-stiff.jl) checks the current
against the mean of the actual raw current and the spectral primitive
of the represented charge. The check also evaluates the actual flight,
the Ampere equation and the Boris kick. The separate [smooth
solution](reference.jl) iterates the mean velocities in BigFloat without
rounding the midpoint and deposition to the storage type. Across these
grids the largest absolute differences in current against that solution
at W = 4096 were 8.9031 × 10⁻⁴ in Float32 and 8.724 × 10⁻¹³ in Float64.
At W = 65,536 the predicted velocity change can be below half a spacing
at unit speed in Float32. A passed residual check cannot recover that
lost displacement.

[Restart checks](restore.jl) use W = 4096, including changed layout
on two ranks. The [shared solver suite](wt182suite.txt) passed 3,805
assertions, including hybrid, spectral, Yee, plate and Krylov checks.
The MPI suite passed [1,635](mpi2.txt), [3,067](mpi4.txt) and
[5,931](mpi8.txt) rank-local assertions. It checks individual cells of
the represented current after independent assembly of the source
planes, including W = 4096 on four and eight ranks.

Use the same commands above with `weights.jl r1` and `weights.jl r2`
for the complete revision. Save the generated per-rank logs with the
extension `.txt` in a separate copy of this directory. [verify.py](verify.py)
recomputes the [counts and error maxima](results.txt) from the a, b
and r files, and checks agreement of each decision across ranks.
