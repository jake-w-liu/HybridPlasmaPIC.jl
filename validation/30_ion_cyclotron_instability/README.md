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

## Growth rates

Peak energies do not test the dispersion of the wave. The case therefore also runs single waves
for about ten growth times and compares growth rate, frequency and ion response with the linear
Vlasov equation ([`anisotropic_growth.jl`](../anisotropic_growth.jl)). For bi-Maxwellian ions with
the distribution `F(v)` along the field, `R = T_⊥/T_∥` and massless electrons, a wave
`B_y + iB_z ∝ exp(i(kx − ωt))` satisfies

    ω + k² + ∫ F(v) (ω − kv + R kv) / (ω − kv − 1) dv = 0.

The ions start on a lattice with evenly spaced velocities along the field, Gaussian weights and
four opposite directions across it. This start has no particle noise, and its beams come back into
phase only after the run. One wave of amplitude `1e-9` is seeded in the magnetic field.

The first run used 16 beams per thermal speed and a seed of `1e-8`. Its rates met every limit, but
the density failed in three runs. The density must stay uniform within `1e-6`, because
the linear equation assumes it. Its error fell 134 times with a ten times smaller seed, so it was
the response of second order to the wave itself.
The runs now use 32 beams per thermal speed and the weaker seed, with unchanged limits.

| Wave | `vth_∥`, `vth_⊥` | `k` | Kinetic `ω` | Kinetic `γ` | Fluid `γ` |
|---|---|---:|---:|---:|---:|
| `wave_k0.5` | 0.4, 1.3 | 0.5 | 0.7103 | 0.3427 | 0.0000 |
| `wave_k0.8` | 0.4, 1.3 | 0.8 | 0.8063 | 0.4816 | 0.0000 |
| `wave_k1.4` | 0.4, 1.3 | 1.4 | 0.8931 | 0.5316 | 0.0000 |
| `weaker_k0.8` | 0.4, 0.9 | 0.8 | 0.6894 | 0.2207 | 0.0000 |

The last column assumes a double-adiabatic pressure. The runs must miss it by at least 20%, so they
show that the solver follows the kinetic rate. The other limits were also set before the first run:
2% for the growth rate and for the ratio of ion velocity to magnetic field, 0.01 for the frequency,
0.02 for the residuals of the fit and 0.01 for the difference between the two halves of the fitted
window. For `wave_k0.8`, twice as many cells, half the time step, twice as many beams, twice as many
positions and a ten times smaller seed may each change the growth rate by at most 1%.
`30_ion_cyclotron_instability_growth.csv` holds the checks and `30_ion_cyclotron_instability_growth_fits.csv` the fits.

### Results

[All checks passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51281548527) at `c15df4b2`.

| Wave | Measured `ω` | Measured `γ` | Error of `γ` | Error of ion response |
|---|---:|---:|---:|---:|
| `wave_k0.5` | 0.7114 | 0.3419 | 0.23% | 0.28% |
| `wave_k0.8` | 0.8070 | 0.4797 | 0.41% | 0.32% |
| `wave_k1.4` | 0.8931 | 0.5288 | 0.54% | 0.24% |
| `weaker_k0.8` | 0.6904 | 0.2195 | 0.56% | 0.11% |

The five changes of cells, step, beams, positions and seed moved the rate by at most 0.27%.
The density stayed uniform within 1.8e-07.

The case is not in the quick set; run it with `--case 30_ion_cyclotron_instability`.
Unit tests: `test/verification/instability_sweep.jl`.
