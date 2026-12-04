# Shock Driver Sweep Validation

Checks the perpendicular-shock driver functions and sweep wrappers at low cost.
The 1D drivers run short evolved shocks; the 3D drivers run zero or one step,
so they are API and restart contract checks, not evolved 3D shocks.

## Gates

1D drivers:

- `run_perp_shock` (M_A = 2, 160 steps): frozen-in ratio within 0.15 of 1;
  finite diagnostics, `1 < n2 < 4`, reflected fraction in [0, 1].
- `reproduce_established_shock` (M_A = 3): the oracle passes.
- `ramp_width_scan` (0 steps): measured width grows with the imposed width and
  the `Bz` jump is 2 within 1e-2.
- `box_length_scan`: rescales `N` with `Lx` (64 to 85 cells) and returns finite
  diagnostics.
- `perp_shock_sweep` and `mach_sweep` at M_A = 2 and 4 (400 steps) give
  identical results. On that sweep: frozen-in error at most 0.08
  (`supercritical_frozen_in_max_abs_error`), compression inside [2, 4]
  (`supercritical_compression_band_violation`), shock speed equal to the
  mass-conservation value `M_A / (n2 - 1)` within 1e-12
  (`supercritical_mass_speed_relative_error`), and reflected fraction in [0, 1]
  (`supercritical_reflected_fraction_contract_error`).
- `convergence_study` (M_A = 4, N = 192 and 256, 12 and 16 particles per
  cell): the largest relative change in downstream compression (`rel_max`) is
  at most 0.15 and `converged` is true.

3D drivers (8 x 4 x 4 cells, 1 particle per cell):

- `run_perp_shock3d` (0 steps): finite diagnostics.
- `four_spacecraft_traces` (1 step): one finite sample per spacecraft; speed
  and normal are `NaN`, since no crossing can be timed from one sample.
- `production_3d_case` (0 steps before and after the checkpoint): the restart
  is bit-identical and diagnostics are finite.
- `shock_campaign_3d` and `compare_dims_shock`: return finite summaries.

## Outputs

The runner writes metric rows to
`artifacts/24_shock_driver_sweep_validation.csv`. The plotter writes a PDF
comparing each error to its tolerance.

## Run

The case is not in the quick set; run it with `--all` or by name:

```sh
julia --project=validation validation/run_validation.jl --case 24_shock_driver_sweep_validation
```
