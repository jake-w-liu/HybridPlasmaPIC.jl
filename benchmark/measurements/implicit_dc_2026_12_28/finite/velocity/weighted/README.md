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
