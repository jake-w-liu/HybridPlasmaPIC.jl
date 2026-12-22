# Production parallel-wave dispersion

This case evolves cold circularly polarized parallel waves through the
production `HallMHDState` and `HybridStepper` solvers. It fits the measured
complex Fourier coefficient to `A exp((gamma - i*omega)*t)` and reports the
signed frequency, growth or damping rate, residuals, conditional slope errors
and window sensitivity.

Run from the repository root after instantiating the validation environment:

```sh
julia --project=validation validation/run_validation.jl --case 34_production_parallel_dispersion --no-plots
julia --project=@v#.# validation/34_production_parallel_dispersion/plot.jl
```

Both commands accept `--artifact-dir`; the suite runner writes case artifacts
under `<root>/34_production_parallel_dispersion/artifacts/`. The plotter needs
PlotlySupply 1.8.0 (see [Plotting](../README.md#plotting)). The case is not in
the default suite (`default = false`).

The wave setup lives in [`parallel_wave_history.jl`](../parallel_wave_history.jl)
and the fit in `_fit_mode_history` ([`mode_history.jl`](../mode_history.jl)).
Their tests are `parallel_wave_history.jl` and `mode_history.jl` in
`validation/test`.

## Matrix and references

There are 40 periodic CPU Float64 profiles. All use density and background
magnetic field equal to one, zero ion and electron temperature, domain length
`2pi`, amplitude `1e-4` and duration 40. The whistler and ion-cyclotron branches
run at modes 1 and 2. Hall resistivity is 0 or 0.03; hybrid resistivity is zero,
and the hybrid setup rejects any other value. The baseline is 16 cells, timestep
0.01 and 16 particles per cell. Separate profiles double the grid
(32 cells), halve the timestep (0.005) or, for hybrid, double the particles per
cell (32). Hybrid runs use eight magnetic subcycles. That gives 2 × 2 × 2 × 3 = 24
Hall and 2 × 2 × 4 = 16 hybrid profiles.

The reference is the cold continuum two-mode system for the transverse velocity
coefficient `u` and magnetic coefficient `B`:

```text
d/dt [u, B] = [[0, i*k], [i*k, i*k^2 - eta*k^2]] [u, B]
```

With the stored helical coefficient `B_y + i*B_z` at positive spatial mode, the
whistler has negative signed `omega` and the ion-cyclotron branch has positive
signed `omega`.

The hybrid initializer loads one eigenmode of the discrete cold CIC system
instead. Let `G_p` be the unit grid mode interpolated to particle `p` and
`Q = mean(abs2(G_p))` over the uniform particle lattice. Deposition is the
adjoint of interpolation, so for the grid velocity coefficient `U` and grid
magnetic coefficient `b`:

```text
dU/dt = i*(Q-1)*U + i*k*Q*b
db/dt = i*k*U + i*k^2*b
v_p(t=0) = U*G_p/Q
```

This follows from depositing `dv_p/dt = i*G_p*U + i*k*G_p*b - i*v_p`;
`Q = 1` recovers the continuum matrix. `Q` comes from the lattice and the CIC
basis, never from a fit. The fitted rates are still compared with the continuum
eigenvalue. Neither reference enters the fit.

Each fit uses the final three quarters of its raw history and must satisfy:

- Relative frequency error at most 3%; absolute growth/damping error at most 0.01.
- Phase and log-amplitude residual RMS at most 0.03.
- First-half versus second-half fitted frequency and rate differences at most
  0.01, and at least two fitted periods.
- Maximum density departure from one at most `1e-6`.

Six further histories measure temporal order with the mode-2 whistler,
16 cells, 16 particles per cell, amplitude `1e-6`, duration 1 and timesteps
0.04, 0.02 and 0.01. The error is the maximum over the history of
`|a(t) - a(0)*exp(rate*t)| / |a(0)|`, where `rate` is the continuum eigenvalue
for Hall and the discrete CIC eigenvalue for hybrid. Both successive orders must
be at least 3.5 for Hall RK4 and 1.5 for hybrid. Limits are fixed; no measured
failure is excluded as a noise floor.

## Artifacts and interpretation

- Every evolved history is saved as time, real and imaginary coefficient and
  magnitude.
- `*_fits.csv` holds every configuration, reference values, the CIC coupling
  `Q`, measured rates, residuals, conditional OLS standard errors and half-window
  differences. `duration` is the whole run; `fit_duration` is the fitted window.
- `*_orders.csv` holds the six temporal errors.
- `*_provenance.toml` hashes the loaded package source, validation helpers,
  active project and manifest, and generated data, and records runtime and
  thread counts. `running` means incomplete; a finished run records `pass` or
  `fail`.
- The summary has 324 metrics: 8 per profile plus 4 order checks.
- The plots compare fitted rates with references, show both temporal error
  curves and one hybrid ion-cyclotron history. The plot-label CSV maps profile
  indices to configurations.

OLS standard errors assume independent residuals of constant variance. They are
conditional regression diagnostics, not confidence intervals for correlated PIC
noise or discretization error. The deterministic cold lattice does not replace
independent-seed uncertainty studies. This case does not cover oblique
propagation, kinetic damping, finite temperature, mass-ratio scans,
electromagnetic PIC, nonperiodic boundaries or GPU/distributed evolution.
Oblique Hall-MHD waves are [case 35](../35_production_oblique_hall/README.md);
remaining work is tracked under P25 in the
[package status](../../docs/OPENCODE_PACKAGE_STATUS.md).

## Fixed-sample cost and accuracy campaign

[`campaign_trial.jl`](campaign_trial.jl) writes the reference and candidate CSV
files for the [matched cost and accuracy scorer](../ERROR_MATCHED_CAMPAIGN.md).
It compares the two production CPU solvers at zero resistivity on the same cold
whistler or ion-cyclotron problem. Both runs start from the same continuous
magnetic and ion velocity perturbation sampled on their own grid or markers;
the dispersion case above keeps the discrete CIC eigenmode for its hybrid runs.

The problem TOML sets `branch`, `mode`, `amplitude`, `sample_interval`,
`intervals` and `reference_uncertainty`. The reference uses the closed-form
continuum branch in a periodic `2pi` box and includes both endpoints.
`reference_uncertainty` is the fixed absolute bound for each component; set it
from independent reference evidence. The variant TOML sets
`solver = "hall"` or `"hybrid"`, `cells`, `particles_per_cell`, `subcycles` and
`dt`. Every configuration must reach each sample time in a whole number of
steps, for example `sample_interval = 0.03125` with `dt = 0.0078125`. The
adapter rejects clock mismatches and never interpolates histories.

```sh
julia --startup-file=no --project=validation \
  validation/34_production_parallel_dispersion/campaign_trial.jl \
  reference problem.toml new-reference-dir
julia --startup-file=no --project=validation \
  validation/34_production_parallel_dispersion/campaign_trial.jl \
  observe problem.toml variant.toml new-observation-dir
```

The output directory must not exist. Use a fresh process for each observation.
`measurement.toml` reports compile, setup and steady-evolution time (including
the sampling diagnostics) and peak process RSS. Measure launch-to-exit wall time
in the supervisor and add it as `wall_ns` to the trial receipt; the phase timers
exclude module loading and output writing. Pin the runtime and package build and
keep the command and log. The cold lattice is deterministic, so use one seed
identifier and several timed repetitions.
