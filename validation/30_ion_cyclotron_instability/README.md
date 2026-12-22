# Case 30 — Electromagnetic ion-cyclotron (EMIC) instability

The `T_⊥ > T_∥` counterpart of the firehose (case 29), run on the 1-D hybrid
engine. Bi-Maxwellian ions sit in a uniform `B₀ = x̂` with isothermal fluid
electrons. The run and the transverse-field diagnostic are the same as the
firehose's. Only the sign of the anisotropy changes.

## Threshold (analytic)

With `A = T_⊥/T_∥ − 1` and `β_∥ = 2 T_∥` (`n₀ = B₀ = 1`):

    unstable ⇔ A > 0.43 / β_∥^0.43   (Gary 1993 marginal-stability fit)

## What is tested

`ion_cyclotron_growth(; vth_par, vth_perp, ...)` calls `firehose_growth` for the
run and applies the EMIC threshold. The gated quantity is `ratio_max`: the peak
transverse energy `½∫(B_y² + B_z²) dx` divided by the background energy `½B₀²L_x`.

| Run | `vth_par`, `vth_perp` | `A` | Gate |
|---|---|---|---|
| unstable | 0.4, 1.3 | 9.6 | `ratio_max ≥ 0.05` |
| sub-threshold | 0.8, 0.9 | 0.27 | `ratio_max ≤ 0.02` |

The case also checks that the threshold flag `unstable_theory` is true for the
first run and false for the second, and that the unstable/sub-threshold energy
ratio is at least 100. Configuration: `N=128`, `Lx=25.6`, `nppc=200`, `dt=0.02`,
1600 steps, `seed=1`.

The case is not in the quick set; run it with `--case 30_ion_cyclotron_instability`.
Unit tests: `test/verification/instability_sweep.jl`.
