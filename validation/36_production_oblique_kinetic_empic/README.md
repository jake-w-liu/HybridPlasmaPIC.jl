# Production oblique Maxwellian electron waves

This standalone case evolves a damped Langmuir-connected electromagnetic
branch of periodic [`EMPIC`](../../src/models/full_pic.jl) with kinetic
Maxwellian electrons, an immobile uniform ion background, and a nonzero
guide field. Both wavevectors have nonzero components parallel and
perpendicular to the guide field. The finite speed of light and all three
field and velocity components are retained.

Run in a fresh Julia process with the validation environment already
instantiated. The observer requires a new evidence directory.

```sh
julia --startup-file=no --project=validation \
  validation/36_production_oblique_kinetic_empic/observe.jl /path/to/new-run
```

The observer leaves raw histories and a receipt even on a rejected fit
or solver error. A completed run returns 0 for passing gates or 1 for a
failed gate. An execution error records its cause and propagates. This
case is outside automatic suite discovery.

## Independent wave reference

The units set electron plasma frequency and one-axis thermal speed to one,
so `k` is measured in inverse electron Debye lengths. In the convention
`exp(i*k·x - i*omega*t)`, the reported signed rates are
`omega_r/omega_pe` and `gamma/omega_pe = Im(omega)/omega_pe`. The field
is `B0 = 0.28 ey`, the signed electron gyrofrequency is `-0.28`, and
`c/vth = 8`. The integer modes (3,4) and (4,3) give `|k| = 0.375` and
angles about 36.9° and 53.1° from the guide field.

The reference solves the linear nonrelativistic Vlasov–Maxwell equations.
Use `R(-s)` for backward gyromotion and `A(s) = integral R(-u) du`
from zero to `s`. Along the orbit the perturbation carries the factor
`exp(i*omega*s - i*k·A(s)*v)`. For an isotropic Maxwellian the
magnetic perturbation is orthogonal to the equilibrium velocity gradient.
The Gaussian current moment therefore gives the conductivity integrand

```text
exp(i*omega*s - |a|^2/2) * (I - a*aᵀ) * R(-s)ᵀ,
a = vth * A(s)ᵀ * k.
```

Nonzero `k_parallel` gives Gaussian decay in time, including at the
damped pole of the analytic continuation. The matrix
`omega^2*I + c^2*(k*kᵀ - |k|^2*I) + i*omega*C(omega)` couples that
conductivity to Maxwell's equations. The reference eliminates the two
transverse rows to find the longitudinal pole, then checks the full
matrix, polarization and Gaussian tail. It continues the positive
warm Langmuir pole from zero guide field in 16 equal increments.
Two fixed Gauss–Legendre rules with separate cutoffs trace every
continuation step. The negative branch is `-conj(omega)`; its full
matrix and polarization are checked separately. The helical
characteristic starting point follows the linear response in
[Qin, Phillips and Davidson, Eq. 8](https://nonneutral.pppl.gov/pdfpapers2007/Qin.Susceptibility.2007.pdf).

## Production measurements

The frozen matrix has two angles and both frequency signs. Each of
the four branches runs three independently seeded baselines and one
paired observation for each of grid, timestep, particle and amplitude
refinement. The baseline uses 24×24 cells, timestep 1/32, 128 electron
markers per cell and initial longitudinal field amplitude 0.004. The
paired runs double cells per direction, halve the timestep, double
markers per cell or halve the initial amplitude separately. The seeds
are 54101, 54103 and 54107. The paired runs use 54101.

Mirrored marker pairs share a position. Each cell repeats its seeded set
of spatial offsets and velocity samples. The quiet-load covariance
matches the supplied thermal variance. Different seeds change the
finite velocity quadrature and higher moments. The continuum reference
provides the initial field, displacement and current moments. This
initialization does not assert an exact particle representation of a
damped continuum eigenmode. The production initialization enforces
Gauss on the actually deposited density.

Each time history has duration 28. All six electric and magnetic
Fourier coefficients, longitudinal electric field, charge and the
second longitudinal harmonic are recorded every 1/16. Real-field
positive-mode coefficients use `2/prod(grid.n)`. Raw magnetic
coefficients retain their half-step time offset. The synchronous
comparison uses the measured electric curl and the centered leapfrog
Faraday update to center the stored magnetic field. The timestep
and sample clock must line up exactly, and both the first and
second harmonics must be below spatial Nyquist.

The shared fitter receives only the measured complex longitudinal
electric series on [8,24]. It uses the dense cadence and its 1/8
subsample. No reference frequency, eigenvector, residual, or
damping estimate enters the fitted values or chooses their windows.
The reference polarization is compared afterwards with the measured
transverse electric and magnetic data left out of the fit.
Gauss, magnetic divergence and the second harmonic have separate
gates. Frequency, damping, residual, signal floor, half-window and
cadence limits are fixed in [`observe.jl`](observe.jl).

The receipt separates conditional OLS slope errors, window and
sampling sensitivity, seed spans, and paired refinement differences.
The three seeds do not establish confidence intervals for correlated
PIC noise. Cadence agreement and wrapped phase increments are measured
sampling checks. They cannot by themselves rule out all aliasing or
finite-particle recurrence.

## Evidence

- `continuation.csv` and `polarizations.csv` hold the computed continuum
  branches, quadrature comparison and polarization values.
- Each seed and refinement has a streamed raw complex history. The
  magnetic offset is explicit so its time centering can be replayed.
- `fits.csv` holds the settings, signed fit outputs and separate
  quality and held-out measurements. `validation_summary.csv` reports
  all gates, including a missing fit or seed ensemble.
- `provenance.toml` records runtime, threads, settings, source and active
  environment hashes, progress, failures, and final artifact hashes.

Source review covers the characteristic moment, guide sign, positive/negative
branch conventions, leapfrog timestamps and production API. Julia execution,
root and fit acceptance, refinement convergence, and resource measurements
are pending for this revision. There is no matched NHDS replay, tabulated
independent complex root or external kinetic time series frozen for this
parameter set. [Case 27](../27_nhds_dispersion_comparison/README.md) uses a
different near-parallel whistler input. Mobile ions, ion/electron mass-ratio
scans, relativistic kinetics, and hardware/backend comparisons lie outside
this case.
