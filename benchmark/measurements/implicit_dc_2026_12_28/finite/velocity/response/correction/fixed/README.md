# Retrying the field solve with fixed particle velocities

A very small correction near a CIC knot can change the rounded
midpoint position and its charge. The linear residual in the combined
direction can then exceed half the norm of the right hand side.
The solver already tested a field correction before halving a rejected
line trial. It now also tries that direction at the end of a failed
linear refinement when the particle rows already meet tolerance.
The new probe counts against the same linear budget and reconstructs
all coupled residuals. The correction must pass the full linear test
before entering the original line search. The final reconstruction,
projection and physical constraints are unchanged.

## Shifted three-plane streams

Use [the original sweep](../../scan.jl) with one Julia 1.13.5, FFTW
and BLAS thread, `--startup-file=no -O1 --check-bounds=yes` and the
test environment. Give the script a new output path and compare its
1,440 rows in order. The [19 changed rows](changes.txt) show the
one-based row number, the original disposition at `53045386` and
the new result. The other 1,421 rows matched exactly. All three
regressions observed when changing the midpoint curl are included.

| Stream outcomes | [Previous solver](../planes/local/wk297scan.txt) | [Fixed-velocity retry](wk304scan.txt) |
| --- | ---: | ---: |
| Axial completions | 949 | 960 |
| Completions with transverse roundoff | 472 | 480 |
| Failed linear reduction | 19 | 0 |

The new cases move every marker in the direction of the electric
force. The remaining 36 cases with stationary markers predate this
change. Convergence within a normwise tolerance does not imply that
every weak physical increment is resolved.

## Histories with unequal steps and masses

The [three-step test](../scan.jl) uses two mobile species in addition
to stationary charge. The second and third intervals divide the
first by powers of two, with the original nonlinear controls.

| Completed through | [Previous solver](../acceptance/wk290split.txt) | [Fixed-velocity retry](wk304split.txt) |
| --- | ---: | ---: |
| First step | 466 | 496 |
| Second step | 380 | 408 |
| Third step | 380 | 408 |

All prior successes survived. Of 30 first-step recoveries, two fail
the line search on the next interval. The 88 second-step refusals
include 82 Float32 and six Float64 histories. A failed call checks
the opening state for mutation. Those checks count toward 10,668
assertions, separately from completed trajectories.

The [serial group](wk304serial.txt) passed 4,034 assertions. The
[192 grid histories](wk304grid.txt) and [676 workload rows](wk304workload.txt)
matched the preceding revision. The [18 explicit histories](wk304named.txt)
still have 15 successful second intervals. [Warm timings](wk304timing.txt),
[work checks](wk304energy.txt) and [storage limits](wk304quant.txt)
are retained separately. These measurements cover a shared Windows
workstation. No throughput gain is asserted.

The pencil implicit EM tests on the candidate based on `53045386`
passed [1,759 assertions at two ranks](wk304impl2.txt),
[3,315 at four ranks](wk304impl4.txt) and
[6,427 at eight ranks](wk304impl8.txt). These are sums over ranks
on one Windows host. They do not qualify multiple nodes or GPUs.
