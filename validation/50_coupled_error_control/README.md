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

## Reference

[reference.jl](reference.jl) solves the equations of the same grid with continuous time. It uses its own
splines, dense matrices as Fourier transforms, and the method of Runge and Kutta of the fourth order with
steps 32 times shorter than the shortest one of the model. The electric field along the wave vectors
follows from the charge at each time. With charges at the nearest node, each step ends at the first
crossing. The errors are therefore those of the time steps only. The error of the grid is not part of this
case.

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

The error at the end is the root mean square over all positions, velocities and fields. The error of an
interval is the largest one of any component, as in the error control.

## Results

The [first combined run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51507885980)
reached its time limit. A partial sweep cannot qualify a shape.

## Running

The case is `default=false` and runs its parts side by side on all threads of Julia.
The hosted workflow runs one job per row and shape, selected by `HPIC_COUPLED_PART`.
Omit it for the full study. Each continuous shape checks eight metrics and NGP checks
four. The seven jobs together must pass all 52 checks. The two fresh-process restores
write their own continuations for byte comparison with the uninterrupted trajectory.
The effectivity measurements share one replay and one budget across all intervals.

```bash
julia --threads=4 --project=validation validation/50_coupled_error_control/run.jl
```

The runner writes the checks to `50_coupled_error_control.csv`, the errors at the end for each step and
tolerance to `50_coupled_error_control_sweeps.csv`, and each accepted interval to
`50_coupled_error_control_intervals.csv`.
