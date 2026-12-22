# Case 29 — Parallel firehose instability

Drives the parallel firehose instability on the existing hybrid engine through
`firehose_growth` (`src/verification/instability_sweep.jl`). A bi-Maxwellian ion
population with `T_∥ > T_⊥` is loaded in a uniform `B₀ = x̂`.

## Threshold (analytic)

The fluid electrons are isotropic, so the threshold depends on the ions alone
(Gary 1993, *Theory of Space Plasma Microinstabilities*):

    unstable ⇔ β_∥ − β_⊥ > 2 ⇔ T_∥ − T_⊥ > B₀² ⇔ vth_∥² − vth_⊥² > 1   (n₀ = B₀ = μ₀ = 1)

## What is tested

Two runs with N = 128, Lx = 25.6, 200 particles per cell, dt = 0.02 and 1600
steps: an unstable case `vth = (1.5, 0.3)` (β_∥ − β_⊥ = 4.32) and a sub-threshold
control `vth = (1.0, 0.8)` (0.72). The diagnostic is the peak transverse
fluctuation energy `δB_⊥ = (B_y, B_z)` as a fraction of the background magnetic
energy. `firehose_growth` rejects a `dt` above its whistler-CFL limit.

Gates (`29_firehose_instability.csv`):

- unstable case reaches at least 0.10 of the background energy;
- sub-threshold case stays at or below 0.02 (particle-noise floor);
- the analytic threshold flag is true for the unstable run and false for the control;
- unstable/stable energy ratio is at least 100.

Unit tests for `firehose_growth` are in `test/verification/instability_sweep.jl`.

## Running

The case is `default=false`.

```bash
julia --project=validation validation/run_validation.jl --case 29_firehose_instability
```
