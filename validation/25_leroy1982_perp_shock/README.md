# Leroy et al. 1982 — Perpendicular Hybrid Shock

Compares a sustained 1D perpendicular hybrid shock with Leroy, Winske,
Goodrich, Wu & Papadopoulos (1982), *The structure of perpendicular bow
shocks*, J. Geophys. Res. 87(A7), 5081–5094, doi:`10.1029/JA087iA07p05081`.

## Reference numbers

- Table 1 (M_A = 6, β_e = β_i = 1, η/4π = 1.2e-4): overshoot
  `B_max/B_2 = 1.26 ± 0.06`, reflected fraction `α = 13.7% ± 4.0%`.
- Table 2 (same case, varying resistivity): overshoot 1.0–1.5, α 10–23%.
- Fig. 10: α rises with M_A.
- The kinetic shock compresses slightly less than the fluid Rankine–Hugoniot
  value.

## Model

`run_perp_shock_leroy` runs Leroy's configuration in the shock rest frame with
no wall: upstream plasma enters at `x = Lx` with speed `V1 = M_A`, downstream
plasma leaves at `x = 0`, and `LeroyBoundary` reinserts exiting downstream ions
from a thermal reservoir. This lets ions reflect at the ramp and form a foot.
The reflecting-wall model `run_perp_shock_rh` reproduces the overshoot and
compression but suppresses α.

Diagnostics are time averages after `t_avg_start`. `overshoot` is the peak
`B_z` near the front over the downstream median. `reflected_flux` (α) is the
back-streaming ion flux in `[xf, xf + window]` over the upstream flux
`n1 V1`, so it depends on `window` (default 8 d_i).

## Gates

Main runs: M_A = 4, 6, 8 with `N = 320`, `Lx = 200` (dx = 0.625 d_i),
96 particles per cell, 1000 steps. Resolution pair: M_A = 6 at `N = 256` and
`N = 512`, 64 particles per cell.

| Metric | Check |
|---|---|
| `frame_M_real_rel_error` | inflow Mach equals M_A (≤ 0.02) |
| `downstream_vs_fluidRH_rel_error` | compression vs fluid RH, M_A = 4, 6, 8 (≤ 0.08) |
| `compression_MA6_vs_fluidRH_rel_error` | compression vs fluid RH at M_A = 6 (≤ 0.03) |
| `overshoot_MA6_real_and_bounded_1.1_2.0` | 1.1 ≤ overshoot ≤ 2.0 at M_A = 6 |
| `overshoot_MA6_inside_Leroy_resistivity_span_1.0_1.7` | 1.0 ≤ overshoot ≤ 1.7 at M_A = 6 |
| `reflected_fraction_rises_with_MA` | α(4) < α(6) < α(8) |
| `reflected_fraction_MA8_reaches_Leroy_regime_gt_3pct` | α(8) ≥ 3% |
| `reflected_alpha_MA6_resolved_foot_floor_gt_3pct` | α(6) ≥ 3% |
| `alpha_MA6_increases_with_resolution` | α at N = 512 > α at N = 256 |
| `overshoot_MA6_decreases_with_resolution` | overshoot at N = 512 < overshoot at N = 256 |

## Limits

The case does not claim Leroy's exact Table 1 values. At these grids the
ion-inertial ramp is under-resolved, which suppresses α and raises the
overshoot, so the gates check only that α rises and the overshoot falls as the
grid is refined.

For finer runs, reduce `dt` with `dx` (the whistler limit scales as `dx²`).
`run_perp_shock_leroy` throws `ArgumentError` when `dt` exceeds that limit;
for example use `N = 1024, dt = 0.005` or `N = 2048, dt = 0.00125`.
`closure = :energy` replaces the default polytropic electrons with Leroy's
electron energy equation (his eq. 6, with Ohmic heating). It lowers the
overshoot and also lowers α. Neither option is used by this case.

## Run

The case is not in the quick set; run it with `--all` or by name:

```sh
julia --project=validation validation/run_validation.jl --case 25_leroy1982_perp_shock
```

The runner writes metric rows to `artifacts/25_leroy1982_perp_shock.csv` and
the plotter writes a PDF of each error against its tolerance. Fast unit tests
for `run_perp_shock_leroy` and the energy closure are in
[`test/verification/shock_sweep.jl`](../../test/verification/shock_sweep.jl) and
[`test/initial_conditions/reflecting_wall_shock.jl`](../../test/initial_conditions/reflecting_wall_shock.jl).
