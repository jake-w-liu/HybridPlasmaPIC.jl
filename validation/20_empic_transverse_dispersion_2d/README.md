# EMPIC Transverse Dispersion 2D

Checks the frequency of a transverse electromagnetic wave in the 2D `EMPIC`
model against the cold-plasma dispersion relation, and checks discrete charge
conservation over the same run.

## Setup

A 32 x 4 periodic `FourierGrid` of size 2π x 2π holds cold electrons
(`n0 = 1`, 80 particles per cell, CIC shape) with `c = 5`. The `m = 1` mode of
`E_y` is seeded with amplitude `1e-3` and the run takes 1000 steps of
`dt = 0.01`. The complex mode amplitude is recorded every step.

## Gates

| Metric | Reference | Tolerance |
|---|---|---|
| `relative_frequency_error` | `omega^2 = omega_pe^2 + c^2 k^2` | 0.03 |
| `charge_conservation_residual` | 0 | 1e-8 (absolute) |

The frequency comes from the shared `_peak_frequency` estimator in
[`validation/common.jl`](../common.jl), which takes the strongest nonzero FFT
peak with three-bin parabolic interpolation. It does not measure damping, can
be biased off-bin, and cannot separate unresolved neighbouring modes.

## Outputs

The runner writes the mode history (`time`, `mode_real`, `mode_imag`,
`mode_abs`) to `artifacts/20_empic_transverse_dispersion_2d.csv`. The plotter
draws that history as a PDF.

## Run

The case is not in the quick set; run it with `--all` or by name:

```sh
julia --project=validation validation/run_validation.jl --case 20_empic_transverse_dispersion_2d
```
