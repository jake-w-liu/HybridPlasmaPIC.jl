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
the density failed in two runs. The density must stay uniform within `1e-6`, because
the linear equation assumes it. Waves near the mesh limit see the beams as separate streams and
amplify rounding noise. The linear equation of these beams predicts a factor of 3e10 for
`wave_k0.9`, where the density was off by 2.6e-4, and 1e6 with twice as many beams.
The runs now use 32 beams per thermal speed and the weaker seed, with unchanged limits.

| Wave | `vth_∥`, `vth_⊥` | `k` | Kinetic `ω` | Kinetic `γ` | Fluid `γ` |
|---|---|---:|---:|---:|---:|
| `wave_k0.3` | 1.5, 0.3 | 0.3 | -0.2603 | 0.2573 | 0.3200 |
| `wave_k0.5` | 1.5, 0.3 | 0.5 | -0.5783 | 0.2750 | 0.5238 |
| `wave_k0.9` | 1.5, 0.3 | 0.9 | -1.3441 | 0.2102 | 0.8807 |
| `weaker_k0.5` | 1.5, 0.6 | 0.5 | -0.5774 | 0.2303 | 0.4548 |

The last column assumes a double-adiabatic pressure. The runs must miss it by at least 20%, so they
show that the solver follows the kinetic rate. The other limits were also set before the first run:
2% for the growth rate and for the ratio of ion velocity to magnetic field, 0.01 for the frequency,
0.02 for the residuals of the fit and 0.01 for the difference between the two halves of the fitted
window. For `wave_k0.5`, twice as many cells, half the time step, twice as many beams, twice as many
positions and a ten times smaller seed may each change the growth rate by at most 1%.
`29_firehose_instability_growth.csv` holds the checks and `29_firehose_instability_growth_fits.csv` the fits.

### Results

[All checks passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51281548527) at `c15df4b2`.

| Wave | Measured `ω` | Measured `γ` | Error of `γ` | Error of ion response |
|---|---:|---:|---:|---:|
| `wave_k0.3` | -0.2574 | 0.2571 | 0.07% | 0.92% |
| `wave_k0.5` | -0.5752 | 0.2745 | 0.17% | 0.75% |
| `wave_k0.9` | -1.3402 | 0.2097 | 0.24% | 0.73% |
| `weaker_k0.5` | -0.5742 | 0.2300 | 0.10% | 0.88% |

The five changes of cells, step, beams, positions and seed moved the rate by at most 0.13%.
The density stayed uniform within 4.7e-08.

## Running

The case is `default=false`.

```bash
julia --project=validation validation/run_validation.jl --case 29_firehose_instability
```
