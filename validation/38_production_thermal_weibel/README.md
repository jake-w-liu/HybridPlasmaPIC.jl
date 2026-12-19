# Case 38 — Stationary thermal Weibel instability

This case evolves unmagnetized, collisionless electrons on a one-dimensional
periodic Fourier mesh with all three velocity components and both
electromagnetic polarizations. The ions supply a uniform, immobile
neutralizing charge. Case 31 uses counterstreaming electrons and measures
field amplification. This case measures the growing pole of a stationary
bi-Maxwellian.

Run from the repository root with the validation environment.

```sh
julia --project=validation validation/38_production_thermal_weibel/run.jl --artifact-dir /path/to/artifacts
```

The case is also discovered by `validation/run_validation.jl` with
`--case 38_production_thermal_weibel --no-plots`. Plotting uses the shared
validation environment and its documented PlotlySupply version.

## Model and independent reference

The reference uses the nonrelativistic Vlasov–Maxwell dielectric in the
unmagnetized limit. In normalized units `ε₀ = n_e = |q_e| = m_e = c = 1`,
therefore `ω_pe = 1`. A Gaussian with one-axis standard deviation `σ` has
density proportional to `exp(−v²/(2σ²))`. The electron distribution has
`σ_x = 1/8` and `σ_y = σ_z = 1/4`, so
`A = T_y/T_x − 1 = 3`. The box length is `2π` and the seeded mode
is `k = 1` along `+x`. [Weibel, 1959](https://doi.org/10.1103/PhysRevLett.2.83) ·
[Kuldinow and Hara, 2025, equations (2.1)–(2.2)](https://doi.org/10.1017/S0022377825000303)

With the convention `exp(i k x − i ω t)` and `ω = i γ`, equation (2.2)
gives the real residual below. The normalized Gaussian time integral avoids
evaluating large complex error functions.

```text
β = γ/(k σ_x)
D(γ) = γ² + (kc)² − ω_pe² A
       + ω_pe² (1+A) β ∫₀^∞ exp(−βu − u²/2) du
```

The bracket is `[0, ω_pe sqrt(A)]`. For positive β the integral multiplied
by β is increasing, so the growing pole is unique. The reference computes
it with two composite Simpson rules, compares their roots and checks both
the residual and a Gaussian tail bound. The expected growth is about
`0.07614647 ω_pe` and the isotropic reference has no positive root.

## Marker spacing

`E_y` is only `γ/k ≈ 0.076` of `B_z`, so it exposes small errors in `J_y`.
One beam `(v_x, v_y)` is a lattice of `N` markers per wavelength, displaced by
`ξ exp(ikx + γt)`. CIC deposition folds its harmonics `M = 1 + ℓN` onto the
seeded mode. Relative to the true displacement current, each contributes

```text
(−1)^ℓ exp(−i ℓ N k v_x t) / M
```

The size depends on `N`, the product of cells and positions per cell. The mesh
spacing alone does not set it. Beams with `N k v_x` near the light frequency
`sqrt(2)` drive `E_y` resonantly. Summing this drive over the beams in
`E_y'' + 2 E_y = −dJ_y/dt` predicts the linear polarization error without a
simulation.

The resolution criterion is a predicted error of at most 0.06, a quarter of the
gate, at `N` and at every integer lattice up to `2N`, for 40, 60 and 80 nodes.
Testing the whole range avoids relying on a spacing where the beams happen to
miss the resonance.

| Positions per cell | `N` | Predicted, 40 nodes | Predicted, 80 nodes |
|---:|---:|---:|---:|
| 1 | 32 | 1.54 | 2.15 |
| 2 | 64 | 0.73 | 0.37 |
| 4 | 128 | 0.108 | 0.108 |
| 8 | 256 | 0.022 | 0.017 |
| 16 | 512 | 0.005 | 0.004 |

Eight positions per cell is the smallest power of two that meets it. Powers of
two keep the marker weights exact multiples of the former ones.

The first hosted run used one position per cell and failed. Its baseline
polarization error was 0.720 and its harmonic ratio 0.114, against limits of
0.24 and 0.08. The time, velocity and amplitude refinements failed the same two
gates; the grid refinement passed. An independent Python and C port reproduced
the hosted baseline `E_y` history to 2e-11. It predicted that the present
profiles pass every gate, with `E_y` errors below 0.007 and harmonic ratios
below 0.004. The port study preceded the choice of criterion.

The present profiles [passed all 117 checks in Julia](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50446603934)
at `ccdf2631`. Growth is within 0.6%, `E_y` errors are at most 0.0064 and
harmonic ratios at most 0.0030.

## Deterministic evolution and measurements

The reference sets the initialization, while the fitter sees only the
production magnetic history. For a cosine seed in `B_z`, Faraday gives
`E_y/B_z = i γ/k` and Ampère gives
`J_y/B_z = −i(kc² + γ²/k)`. The initial electron velocities are at the
same integer time as the fields. Integrating the perturbing Lorentz force
along the unperturbed orbits gives the first-order load with
`d = γ + i k v_x`:

```text
δv_x = (q_e/m_e) v_y B_z / d
δv_y = (q_e/m_e) i B_z/k
δx   = δv_x/d
```

Particle initialization takes the real part of these amplitudes times
`exp(i k x)`. The production integrator performs the one-time half-step
priming. Every marker position repeats identical weighted velocity streams
before perturbation. The longitudinal Gaussian uses a midpoint rule across
`±6σ_x` with the represented second moment matched to `σ_x²`.
Each transverse Gaussian uses three Gauss–Hermite nodes, which reproduce
moments through degree five. Refinement doubles the longitudinal
velocity nodes. The same-mesh isotropic control starts with a magnetic
seed and no particle or electric perturbation.

Baseline parameters are 32 cells, 8 marker positions per cell, `dt = 1/32`,
40 longitudinal nodes and a magnetic seed of `2^-14`. Grid, time, velocity,
position and amplitude refinements change one parameter each. The grid
refinement keeps the positions per cell, so it also halves the marker spacing.
The duration is 48. The fit window `[16,48]` is sampled every `1/4` and
refitted at cadence `1/2`. Raw half-time `B_z` and `J_y`, centered `B_z`, and integer-time `E_y` are recorded.
Centering adds `−dt/2 * (curl E)_z` to the carried magnetic field.
The current ratio uses the uncentered magnetic field at its own half
time. Changes in count, weight, ID, tag, charge/mass or accepted time
levels stop the case. All histories must remain finite with periodic
particle ownership.

| Gate | Limit |
|---|---:|
| Relative growth error | 0.18 |
| Absolute fitted real frequency | 0.02 |
| Fitted amplitude e-folds | at least 1.5 |
| Phase and log-amplitude RMS | 0.10 and 0.12 |
| Conditional growth standard error | 0.01 |
| Growth changes between half windows and cadences | 0.02 and 0.005 |
| Maximum paired refinement change / reference growth | 0.12 |
| Relative held-out electric and current polarization residual | 0.24 and 0.22 |
| Relative orthogonal polarization and longitudinal field | 0.02 each |
| Normalized Gauss residual and relative higher harmonics | 1e-8 and 0.08 |
| Absolute deposited charge accounting error | 1e-12 |
| Relative represented total energy drift | 0.01 |
| Isotropic peak magnetic amplitude / seed | 4 |

Each run preserves a separate attempt with the raw histories, reference,
fits, source hashes and metrics. Conditional fit errors describe the
chosen window. Joint refinement of the spatial and velocity quadratures
and a hosted run of the present profiles remain to be qualified.
