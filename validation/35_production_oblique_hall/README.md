# Production oblique Hall-MHD histories

This case advances the periodic Hall-MHD RK4 solver (`HallMHDState`,
`step_hall_mhd!`) at 30 and 60 degrees between the wavevector and the uniform
magnetic field. It records the density, velocity and magnetic Fourier
components, then fits one measured complex component to
`A exp((gamma - i*omega)*t)`. Signed frequency and numerical growth/damping are
compared with an independent linear fluid reference.

```sh
julia --project=validation validation/run_validation.jl --case 35_production_oblique_hall --no-plots --artifact-dir /path/to/new-run
julia --project=/path/to/plot-environment validation/35_production_oblique_hall/plot.jl --artifact-dir /path/to/new-run/35_production_oblique_hall/artifacts
```

The plot environment needs PlotlySupply 1.8.0, DelimitedFiles and TOML (see
[Plotting](../README.md#plotting)). Use a fresh artifact directory: the case
refuses to overwrite an existing receipt or raw history. It is not in the
default suite (`default = false`).

Known issue: `_oblique_source_hashes` in [`run.jl`](run.jl) still hashes
`docs/OBLIQUE_HALL_VALIDATION_PLAN.md`, which no longer exists, so the case
stops with a file error before the first profile until that entry is removed.

The reference, initializer and sampler live in
[`oblique_hall_history.jl`](../oblique_hall_history.jl); the eigenproblem comes
from `test/oracles/hybrid_dispersion_oracle.jl` and the fit from
`_fit_mode_history` ([`mode_history.jl`](../mode_history.jl)). The tests are in
`test/test_oblique_hall_history.jl`.

## Reference equations

Use `exp(i*k*x - i*omega*t)`, `n0 = |B0| = 1`, zero background flow,
`B0 = (cos(theta), sin(theta), 0)` and `k > 0` along `x`. The grid is one
dimensional with three vector components. The momentum equation carries
`Ti*grad(n)` and the isothermal electron pressure `pe = Te*n`, so the linear
pressure coefficient is `C = Ti + Te`. For `q = (delta_n, u_x, u_y, u_z, b_y, b_z)`,
with `c = cos(theta)` and `s = sin(theta)`:

```text
d(delta_n)/dt = -i*k*u_x
du_x/dt       = -i*k*(C*delta_n + s*b_y)
du_y/dt       =  i*k*c*b_y
du_z/dt       =  i*k*c*b_z
db_y/dt       =  i*k*(c*u_y - s*u_x) - k^2*c*b_z
db_z/dt       =  i*k*c*u_z + k^2*c*b_y
```

The test checks every reference eigenvector against this matrix and against
the scalar dispersion polynomial. The oracle works in
`(u_x, u_y, u_z, b_x, b_y, b_z, delta_p)`. For each nonzero propagating root
the density is recovered as `delta_n = k*u_x/omega`, which also holds at `C = 0`;
the code checks `delta_p = C*delta_n` and `b_x = 0`. Frequencies must be real.

The physical 7-vector `(delta_n, u_x, u_y, u_z, b_x, b_y, b_z)` is normalized to
unit Euclidean norm, with its largest component real and positive. Each real
field starts as background plus `amplitude*real(v*exp(i*k*x))`. The measured
coefficient of every component is `2*mode_amplitude(field, g, (mode,))/n`;
the factor two accounts for the conjugate mode of a real field. The fit uses the
initially largest component.

## Branch tracking

Branch labels follow continuous eigenvectors, not frequencies re-sorted at each
angle. At `theta = 0` the seeds are

```text
whistler       (sqrt(k^4 + 4k^2) + k^2)/2
ion-cyclotron  (sqrt(k^4 + 4k^2) - k^2)/2
acoustic       k*sqrt(C)          (warm only)
```

multiplied by the frequency sign. Seeds closer than
`1e-6*max(1, max|root|)` are rejected, and there is no cold acoustic branch.
Tracking steps the angle in 0.1-degree increments. At each step it chooses the
one-to-one assignment that maximizes total eigenvector overlap, and requires
every matched overlap to be at least 0.8 and the gap to the next-best assignment
to exceed `1e-3`. Ambiguous steps, degenerate or near-zero roots raise errors.
Supported angles are `[0, 90)` degrees.

## Matrix and gates

There are 60 profiles: angles 30 and 60 degrees; `(Ti, Te) = (0, 0)` with two
branches or `(0.3, 0.2)` with three; both frequency signs; and three
resolutions. All use mode 1, `L = 2pi`, amplitude `1e-5` and duration 80.
Baseline is 16 cells and `dt = 0.01`; grid refinement is 32 cells and time
refinement is `dt = 0.005`.

Each fit uses the final three quarters of the history. Per profile:

- Signed relative frequency error at most `1e-3`; absolute rate error at most `1e-4`.
- Phase and log-amplitude residual RMS at most `1e-3`; half-window frequency
  and rate differences at most `1e-4`; at least two periods.
- Full 7-vector history error at most `1e-3`: the maximum of
  `|q(t) - q(0)*exp(-i*omega*t)| / |q(0)|` over the measured vectors `q`, with
  the reference `omega`. Finite-amplitude effects count toward this error.
- Polarization leakage (the part of `q(t)` outside the reference eigenvector,
  relative to `|q(t)|`) at most `1e-3`.
- Relative periodic mass error and maximum change of the longitudinal field
  `B_x` each at most `1e-12`.

For each branch, angle, temperature and sign, the grid- and time-refined
frequencies must agree with baseline to `1e-4` and rates to `1e-5`.

Twelve more histories measure time order: mode-2 whistler at 30 degrees, both
temperatures and signs, 16 cells, amplitude `1e-6`, duration 1 and
`dt = 0.04, 0.02, 0.01`. Both consecutive orders of the full-vector error must
be at least 3.5. The summary has 748 metrics (11 per profile, 80 refinement
checks, 8 order checks). The reference is used for initialization and
comparison only; it never enters the fit.

## Artifacts and scope

Each raw CSV holds time and the real and imaginary parts of all seven
components, streamed as the run proceeds so a failed evolution keeps its
completed prefix. Branch CSVs keep every continuation node; the seed node's
assignment gap is NaN because seeds are identified by closed-form frequency.
`*_fits.csv` records signed rates, residuals, conditional OLS standard errors,
half-window differences, exact fit indices, density bounds and full-vector
errors. `*_orders.csv` holds the temporal errors. The receipt hashes source,
environment and artifacts, and records initial eigenvectors, completed profiles
and any failure cause; its status is `running`, `pass`, `fail` or `error`.

The OLS errors are conditional regression diagnostics, not confidence intervals
for correlated simulation noise. These ideal-fluid modes have zero physical
growth/damping, so the measured `gamma` checks numerical behavior only. This
case does not cover kinetic damping, oblique hybrid PIC, electron inertia or
mass-ratio scans, anisotropic or evolving pressure, multidimensional spatial
convergence, nonperiodic boundaries or GPU/distributed runs. Remaining wave
work is tracked under P25 in the [package status](../../docs/OPENCODE_PACKAGE_STATUS.md).
