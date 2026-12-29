# Case 50 — Accuracy of the coupled error control

The [coupled error control](../../docs/EMPIC_COUPLED_ERROR_CONTROL.md) advances particles and fields
together. It compares a step by the method of Euler with one by the method of Heun, takes their
difference as the error, and shortens the interval if that exceeds the tolerance. This case asks
three questions:

- Does the error at the end fall with the square of the step, and in proportion to the tolerance?
- Is the estimate close to the true error, also when particles cross from cell to cell?
- Does a saved run continue with the same bits in a new process?

The force on a particle has a kink where it enters another cell, so the usual proof of the order does
not apply there. With charges at the nearest node the force even jumps, and the model must find the
time of each crossing.

## Setup

Fast electrons and slower ions with four times the mass start at irregular places. An electromagnetic
wave and a uniform magnetic field act on them. All scales are of order one: the box, the speed of
light, the density and the electron mass are 1, the charges are ±2, and a run lasts 1/2. Most electrons
cross one or two cells.

| Runs | Model | Particles and cells | Shapes |
| --- | --- | --- | --- |
| `line` | `EMPIC1D` | 16 on 8 cells | CIC, TSC, PCS |
| `plane` | `EMPIC`, relativistic | 32 on 8 × 6 cells | CIC, TSC, PCS |
| `line_ngp` | `PlanarNGPEMPICStepper` | 16 on 8 cells | NGP |

The `error-control-icn` workflow group repeats the six continuous profiles
with the [additional Maxwell correction](../../docs/EMPIC_COUPLED_ERROR_CONTROL.md#optional-second-maxwell-correction).
Each name starts with `icn_`. The initial particles and fields, reference,
step sizes, tolerances, metrics and limits stay fixed. Each restart also
constructs its destination with the selected pair. The original
`error-control` group still runs all seven original profiles.

The `error-control-event` group repeats the NGP case as `event_line_ngp`.
Only the [recommendation after a jump](../../docs/EMPIC_COUPLED_ERROR_CONTROL.md#recover-a-trial-horizon-after-an-early-jump)
changes. The same four limits apply, including the fit against the proposed
maximum steps. Actual accepted flight lengths do not replace the fit inputs.

The separate `error-control-box` group runs `box_pcs` and `icn_box_pcs`
with 32 relativistic markers in a periodic box of lengths 1, 3/4 and 3/4.
Its 4 × 3 × 3 grid has a nonzero Fourier mode along each axis. In addition
to the transverse fields of the plane, the initial electric field has a
component `sin(2πz/Lz)/5` along x. Both runs use the same seed, duration,
steps, tolerances and eight checks as each continuous profile above.
The only difference between the two runs is the Maxwell correction.

## Reference

[reference.jl](reference.jl) solves the equations of the same grid with continuous time. It uses its own
splines, dense matrices as Fourier transforms, and the method of Runge and Kutta of the fourth order with
steps 32 times shorter than the shortest one of the model. The electric field along the wave vectors
follows from the charge at each time. For nearest-node charges, probe the
turning points of a cubic interpolant as well as the endpoint. Integrate
again at each probe and bisect the first detected change of ownership.
At an initial tie the upper node owns the charge. An outward velocity
transfers it to the adjacent node at the cut, even at the final output
time. A stationary marker keeps its owner. This distinction affects both
the force on a tracer and the longitudinal field of a charged marker.
The turning points allow an exit and return within one step. Finer steps
still matter when an orbit turns too quickly for the cubic to resolve it.
This comparison keeps the grid fixed.

On a short periodic axis a spline can reach multiple images of one
node. The reference first wraps each position in physical coordinates,
then converts to cell units and adds each image inside the spline.
[Large windings and tensor products](../../benchmark/measurements/coupled_empic_history_2026_12_28/orders/wrapping/README.md)
include exact image sums and a check of the four original order misses. The widest shape,
PCS, extends two cells in each direction. Halfway between two nodes of
a three-cell axis, their weights are 23/48 each. The third node receives
1/48 from each side. This same distribution determines charge, current
and the force on every marker.

The [tests](../test/coupled_error_control.jl) compare this reference with exact solutions: an oscillation
of cold electrons, circles in a magnetic field, a wave in vacuum and charges that change their node.

## What is compared

The limits were fixed before the first run.

| Quantity | Limit |
| --- | ---: |
| Exponent of the error in the step, from 1/16 to 1/256 | 2 ± 0.25 |
| Exponent of the error in the tolerance, from 2^-6 to 2^-14 | 1 ± 0.25 |
| Change of the reference with twice the steps | 5% of the smallest error |
| True error of each accepted interval | the tolerance |
| Ratio of the estimate to the true error of the method of Euler | at least 1/2 |
| Effectivity from `empic_error_effectivity` against the true one, in intervals without a crossing | 1% for Euler, 5% for Heun |
| Bits after continuing from a checkpoint and from an archive in a new process | equal |

Compute a mean squared error separately for position, velocity, electric
field and magnetic field. The endpoint error is the square root of the sum
of these four means. The interval error is the largest error of any
component, as in the error control.

One fresh Julia process restores each file into a separate model and
advances it one step. Compare both continuations with the uninterrupted
parent run. The original check covered the published clocks, particles
and electric and magnetic fields. The extended check also compares the
current, both charge densities and every stored value in the next raw
checkpoint on the same host and Julia build. The log reports file-byte
identity separately. Run [the restart check](../../benchmark/coupled_restart.jl)
alone to inspect each format and the first differing field.

## Results

The [first combined run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51507885980)
reached its time limit. A partial sweep cannot qualify a shape.

The [seven jobs at `fb064f9e`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51875245473)
completed all 52 measurements. Four step exponents fell outside [1.75, 2.25].
All tolerance fits, reference checks, comparisons of individual continuous
intervals and fresh-process continuations passed.

| Shape | Line step | Line tolerance | Plane step | Plane tolerance |
| --- | ---: | ---: | ---: | ---: |
| CIC | 2.094 | 1.004 | **2.360** | 0.975 |
| TSC | 2.073 | 1.004 | **2.328** | 1.006 |
| PCS | 2.051 | 1.003 | **2.278** | 1.011 |
| NGP | **1.670** | 0.867 | — | — |

The slope for the first halving was 3.57 for plane CIC and 0.88 for
line NGP. For the last halving it was 2.00 and 1.89 respectively.
The full five-point fit remains the acceptance test.

### The highest-frequency vacuum mode on the accepted grid

[`coupled_convergence.jl`](../../benchmark/coupled_convergence.jl)
repeats the step fits and advances a traveling vacuum wave on the
same positive intervals. Each interval is prescribed separately.
The wave gain is the absolute value of the final amplitude divided by
the initial one. It can be compared with the product of the exact
one-step stability polynomials at the measured widths.

The [plane CIC run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51911340730/job/160497106241)
at `1c874b57` gave a gain of 41.8352 with eight steps of 1/16.
The complex amplitude ratio differed from the predicted transfer by
5.73 × 10⁻¹⁴. With the second Maxwell correction the gain fell to
0.02975. In the coupled problem the transverse error at the highest
wave number fell from 0.1571 to 0.00555. This isolates a strong
dependence on the field update at the coarsest step.

The [line NGP run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51911340730/job/160497106204)
at 1/16 had 13 crossings under either policy. Recovering the horizon
reduced the accepted intervals from 25 to 16 and increased the coarse
endpoint error from 0.00619 to 0.01363. The slope improved from
1.670 to 1.891. The improved slope alone does not establish a smaller
error or a faster run at matched accuracy.

The [December 27 measurements](../../benchmark/measurements/coupled_2026_12_27/README.md)
repeat the comparison on all three plane shapes. At 1/16 the transverse
fields at the largest retained wave number account for 71.5%, 64.6%
and 56.0% of the **squared** endpoint error for CIC, TSC and PCS.
The second correction reduces those fractions to 7.1%, 3.1% and 1.6%.
For NGP, the vacuum wave alone has an error exponent of 2.221 on the
uniform grid, 1.658 on the original sequence of accepted flights and
1.927 after horizon recovery. These comparisons isolate effects of the
field update and the event times. All four original fits still fail.

### Additional policies

The [second Maxwell correction at `3554de3d`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51886895129)
passed all 48 continuous-shape checks. The `error-control-icn` group
repeats the original six studies with the same grids, slopes and limits.
It uses `:projected_euler_heun_icn_v1`. The earlier results above still
apply to `:projected_euler_heun_v1`.

| Shape | Line step | Line tolerance | Plane step | Plane tolerance |
| --- | ---: | ---: | ---: | ---: |
| CIC | 2.005 | 1.010 | 1.923 | 1.011 |
| TSC | 2.012 | 1.007 | 1.930 | 0.997 |
| PCS | 2.018 | 1.006 | 1.946 | 0.998 |

The [NGP run at `d7a7b8fe`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51889633321/job/160446721390)
passed all four checks with `event_growth = :recover_horizon_v1`. The
step order was 1.891, the tolerance order was 0.873 and the reference
discrepancy was 7.14 × 10⁻⁹. Both restorations passed the original
continuation check. This run retained the original Maxwell correction.
The workflow's separate tools job failed a Case 32 history check.
After the history test included the CSV header and all 65 samples, the
[tools job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51893414926/job/160439902453)
passed 4,326 checks.

### Full-state continuation

The [first extended check](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51915292561/job/160509658872)
compared the serialized files directly and failed. At `6d712901` the
[six continuous line profiles](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51917123785/job/160515526195),
[six plane profiles](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51917123785/job/160515526160)
and [two nearest-node profiles](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51917123785/job/160515526011)
all repeated the full-duration step from both formats. All 28 comparisons
matched the published arrays byte for byte and the complete decoded
checkpoint, including the bits of the floating-point values. Only five
serialized files were themselves byte-identical. Use the stored values
to check continuation. File reproducibility is a separate result.

At the same revision, the [additional Maxwell correction](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51917802121)
passed all 48 checks on the continuous shapes. The [nearest-node
recovery policy](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51917797653/job/160522881254)
passed all four checks with the reference that probes turning points.
These policies retain their separate names and results. The four
missed orders of the original profiles remain recorded above.

### Exact cuts in the nearest-node reference

The earlier reference rounded initial ties to even and waited for a
marker to move strictly past a cut. In the [two-charge test](../test/coupled_error_control.jl)
the markers reach ±1/8 together at time 1/8. The electric field there
must already be `[0, −1/(2π), 0, 1/(2π)]`. The earlier reference gave zero.
With the corrected ownership rule, a Julia 1.13.5 Windows run changed
the two reference endpoints at 2,048 and 4,096 steps by at most
1.28 × 10⁻¹⁵ in any component of the Case 50 initial-value problem.
The original NGP step fit still missed the limit at 1.670. Horizon
recovery gave 1.891. Both tolerance fits and all four raw and archive
continuations passed.

### Overlapping periodic images in the box

The earlier reference used the closest image only. A uniform electric
field then gave a tracer on a two-cell TSC grid just 7/8 of the correct
acceleration at the first node. The two three-cell axes of the box
expose the same defect with PCS. Both step and tolerance sweeps reached
an apparent error floor near 0.00170 even though doubling the reference
steps passed its check.

| Profile | Step order, closest image | Step order, all images | Tolerance order, closest image | Tolerance order, all images |
| --- | ---: | ---: | ---: | ---: |
| `box_pcs` | **0.989** | 2.008 | **0.223** | 1.000 |
| `icn_box_pcs` | **0.694** | 2.010 | **0.116** | 1.002 |

With all images, the [two profiles](../../benchmark/measurements/coupled_2026_12_27/metrics.tsv)
passed all 16 checks. Each measured 128 accepted intervals, including
18 with a change of cell, and continued in a fresh process from both
formats. The 140 sweep errors on the earlier fourteen profiles were
unchanged. These are temporal comparisons on the specified grids.
The [hosted box checks at `d738850e`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51981260175)
passed all 16 checks again, including both fresh-process comparisons
with zero error. The tools job passed. This workflow covered just the
two new profiles. The four misses in the combined 120-check campaign
remain open.

## Running

The case is `default=false` and runs its parts side by side on all threads of Julia.
The hosted workflow runs one job per row and shape, selected by `HPIC_COUPLED_PART`.
Omit it for the full study. Each continuous shape checks eight metrics and NGP checks
four. The seven jobs together must pass all 52 checks. The two fresh-process restores
write their own continuations for byte comparison with the uninterrupted trajectory.
The effectivity measurements share one replay and one budget across all intervals.
Set `HPIC_COUPLED_PART=box_pcs` or `HPIC_COUPLED_PART=icn_box_pcs` to
run one of the two additional box profiles.

```bash
julia --threads=4 --project=validation validation/50_coupled_error_control/run.jl
```

The runner writes the checks to `50_coupled_error_control.csv`, the errors at the end for each step and
tolerance to `50_coupled_error_control_sweeps.csv`, and each accepted interval to
`50_coupled_error_control_intervals.csv`.
