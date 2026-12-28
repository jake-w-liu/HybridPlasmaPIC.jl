# A second current when the nearest axial field fails

On a line the axial curl vanishes. For fixed particle velocities
the axial current J does not depend on the field. If the nearest
representable E to E₀ − hJ misses the tolerance in that row, any
field correction at the same J must fail.

The Float32 recovery already tried moving a resolved kick one
velocity spacing toward a smaller mean current. If this also fails
the nearest-field check, the solver now tries the neighbor on the
opposite side of the full Boris kick rounded once at the original
gather. A marker can move at most the original spacing in this
proposal. The four passes, iteration limits, physical map and
acceptance tests are unchanged. It reuses GMRES scratch.

## Unequal intervals

The [previous run](../wk304split.txt) completed 408 of 496 histories.
[The new run](wk334split.txt) completed 416 and passed 10,780 checks
including rollback. The [4,186 serial checks](wk334full.txt) cover
both signs and forcing policies. The [shifted streams](wk334weak.txt)
matched all 1,440 original rows. In 108 histories there were 4,980
stationary markers. None missed a native two-half-kick update, but a
separately rounded full kick would move 3,984 of them.

| Remaining obstruction at last iterate | Float32 | Float64 |
| --- | ---: | ---: |
| No E and J in the measured binades | 24 | 0 |
| Other failures with fixed J | 46 | 3 |
| Feasible scalar targets, line or projection still fails | 4 | 3 |

[lattice.jl](lattice.jl) uses the greatest common divisor of the E
spacing and h times the J spacing. If the distance of E₀ to this
lattice exceeds the absolute allowance, no pair in those binades can
work. [These measurements](wk334resolved.txt) leave 80 unresolved
histories. They cannot exclude other binades.

## Independent calculation

In a [wider study](axial.jl), the [earlier solver](widebase.txt)
completed 4,193 of 5,400 histories. The [new solver](wideproposal.txt)
completed 4,255. Every previously successful output row matched.
The [62 gains](gains.txt) had correct impulse and kinetic signs under a
separate 256-bit solution of the three-plane equations. The largest
velocity error was 1.443 Float32 epsilons and the largest relative
particle work error was below 3.17 × 10⁻⁷. Relative kinetic changes
still missed the reference by as much as 9.25%. Large masses amplify
rounding of small velocity changes. Rounding the reference velocities
to Float32 gave almost the same error. The largest remaining
difference was 0.0292% of the exact change.

[gains.txt](gains.txt) lists the trial, eight design coordinates,
wrong and missed impulses, velocity error in epsilons, reference
kinetic change, measured change and work, their relative errors and
relative axial field error. [rounding.txt](rounding.txt) lists the
trial, reference rounding error, additional error, combined error and
number of differing velocities. The three errors are signed fractions
of the reference change. The repeat reproduced all 62 observations.

On the shared host the timed sweep took [30.83 s](wk334old.txt)
and allocated 6.541 GiB before the correction, versus [38.30 s](wk334new.txt)
and 6.544 GiB afterwards. These measurements do not show a speedup.

## Reproduction

Use Julia 1.13.5 with one Julia, BLAS and FFTW thread from the
checkout root, startup disabled, bounds checking and optimization
level one. The control was `c12fad74` and the candidate was
`cb224f94` plus the correction. Run [scan.jl](../../scan.jl),
[lattice.jl](lattice.jl) and [weak.jl](weak.jl) with the latter
taking a destination path. For the wider grid run `axial.jl DIR base`
on the control and `nearest.jl DIR proposal` on the candidate.

Run [continue.jl](continue.jl) in three fresh processes with
`before DIR` on the control, then `write DIR` and `read DIR` on the
candidate. The [original](wk338before.txt) and [current](wk338write.txt)
writers passed 4 and 48 assertions. The [reader](wk338read.txt)
passed 208 and reproduced the uninterrupted endpoint from both file
formats. The first driver passed named tuples to a helper expecting
path/value pairs. All 16 comparisons errored. Both records now pass
through the test suite's content collector. A first lattice run lacked
the prior scan file and the first serial command named a nonexistent
test prefix. Both were rerun with the original inputs and full group.
