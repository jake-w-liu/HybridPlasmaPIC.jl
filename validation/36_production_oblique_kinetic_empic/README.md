# Production oblique Maxwellian electron waves

This case evolves the damped Langmuir-connected electromagnetic
branch with periodic 2D [`EMPIC`](../../src/models/full_pic.jl): kinetic
Maxwellian electrons, an immobile uniform ion background and a nonzero guide
field. Both wavevectors have components parallel and perpendicular to the guide
field. The finite speed of light and all three field and velocity components are
retained.

Run in a fresh Julia process with the validation environment instantiated:

```sh
julia --startup-file=no --project=validation \
  validation/36_production_oblique_kinetic_empic/observe.jl /path/to/new-run
```

The observer requires a new output directory. The suite also runs this case
when selected explicitly or with `--all`:

```sh
julia --startup-file=no --project=validation validation/run_validation.jl \
  --case 36_production_oblique_kinetic_empic --artifact-dir /path/to/artifacts
```

The suite puts every attempt in a fresh subdirectory and plots measured
frequencies and damping rates against the independent reference. Pass
`--no-plots` to collect evidence without the shared plotting environment.
Both entry points exit 1 if a gate fails. An execution error is recorded in
the receipt and rethrown. Raw histories and receipts remain available.

## Independent wave reference

[`reference.jl`](reference.jl) uses only LinearAlgebra and Gaussian moments; it
reads no production field and does not call the fitter. Units set the electron
plasma frequency and one-axis thermal speed to one, so `k` is in inverse
electron Debye lengths. With `exp(i*k·x - i*omega*t)`, the reported rates are
`omega_r/omega_pe` and `gamma/omega_pe = Im(omega)/omega_pe`. The guide field
is `B0 = 0.28 e_y` (signed electron gyrofrequency `-0.28`) and `c/vth = 8`.
Modes (3,4) and (4,3) give `|k| = 0.375` at about 36.9° and 53.1° from the guide
field.

The reference solves the linear nonrelativistic Vlasov–Maxwell equations. Let
`R(-s)` be backward gyromotion and `A(s)` the integral of `R(-u)` from 0 to `s`.
Along the orbit the perturbation carries `exp(i*omega*s - i*k·A(s)*v)`. For an
isotropic Maxwellian the magnetic perturbation is orthogonal to the equilibrium
velocity gradient, and the Gaussian current moment gives the conductivity
integrand

```text
exp(i*omega*s - |a|^2/2) * (I - a*aᵀ) * R(-s)ᵀ,
a = vth * A(s)ᵀ * k.
```

Nonzero `k_parallel` gives Gaussian decay in `s`, including at the damped pole
of the analytic continuation. The dispersion matrix is

```text
omega^2*I + c^2*(k*kᵀ - |k|^2*I) + i*omega*C(omega)
```

The reference eliminates the two transverse rows to find the longitudinal pole,
then checks the full matrix, the polarization and the Gaussian tail bound. It
continues the warm Langmuir pole from zero guide field in 16 equal steps, with
two fixed Gauss–Legendre rules and separate cutoffs; the two must agree to
`5e-9` at every step. The negative-frequency branch is `-conj(omega)`, with its
own matrix and polarization checks. The helical characteristic follows the
linear response in
[Qin, Phillips and Davidson, Eq. 8](https://nonneutral.pppl.gov/pdfpapers2007/Qin.Susceptibility.2007.pdf).

## Production measurements

The matrix ([`history.jl`](history.jl)) has two angles and both frequency
signs. Each of the four branches runs three seeded baselines (seeds 54101,
54103, 54107) and one paired run per refinement at seed 54101, giving 28
profiles:

| Setting | Baseline | Refinement |
| --- | --- | --- |
| Cells for mode (3,4) | 16 × 12 | 24 × 18 |
| Timestep | 1/32 | 1/64 |
| Markers per cell | 2048 | 4096 |
| Initial longitudinal field amplitude | 0.004 | 0.002 |

Each refinement changes one setting. The box holds one wavelength along each
axis, and mode (4,3) swaps the two cell counts. Markers come in mirrored
velocity pairs at a shared position, and every cell repeats its seeded set of
spatial offsets and velocities. These are one randomly shifted Hammersley set in
five dimensions. The velocities are uniform along the guide field up to five
thermal speeds and Gaussian with 1.5 times the thermal width across it. Marker
weights restore the Maxwellian. The quiet load matches the thermal covariance to
`1e-12`; seeds change the finite velocity quadrature and higher moments. Markers
use the TSC shape.

The continuum reference supplies the initial displacement, current and fields.
This does not claim an exact particle representation of a damped continuum
eigenmode: a displaced Maxwellian with the pole's own fields also starts free
light waves. The reference finds the four light-wave poles and changes the
transverse starting fields so that none of them is excited. The change is at most
2% of the longitudinal field. `init_empic!` enforces Gauss's law on the deposited
density, which carries the particle shape factor; the transverse fields are
scaled by the same factor. The polarization checks use later data and the
unchanged polarization of the damped pole.

Each history runs to `t = 28` and records every 1/16: all six electric and
magnetic Fourier coefficients, the longitudinal electric field, charge and the
second longitudinal harmonic. Positive-mode coefficients of real fields use
`2/prod(grid.n)`. Raw magnetic coefficients keep their half-step offset; the
synchronous value is centered with the measured electric curl and the leapfrog
Faraday update. The timestep must land exactly on the sample clock, and the first
and second harmonics must be below spatial Nyquist.

The shared fitter receives only the measured complex longitudinal electric field
on `t ∈ [8, 24]`, at the 1/16 cadence and at its 1/8 subsample. No reference
value enters the fit or chooses its window. The reference polarization is then
compared with the transverse electric and magnetic data that the fit did not use.
All limits are fixed in `_KEMPIC_GATES` in [`observe.jl`](observe.jl):

| Check | Limit |
| --- | --- |
| Frequency, relative | 0.08 |
| Damping rate, relative | 0.50 |
| Signed damped branch, periods, signal floor | correct sign and `gamma < 0`; ≥ 2 periods; ≥ 0.005 |
| Phase / log-amplitude residual RMS | 0.25 each |
| Half-window change in `omega` / `gamma` | 0.18 / 0.09 |
| Conditional OLS standard error, `omega` / `gamma` | 0.025 each |
| Dense vs coarse cadence, `omega` / `gamma` | 0.02 each; coarse phase step ≤ π/3 |
| Held-out electric / magnetic polarization | 0.60 each |
| Normalized Gauss and `div B` residual | `1e-8` each |
| Second harmonic, relative | 0.20 |
| Seed span, `omega` / `gamma` | 0.08 / 0.045 |
| Paired refinement change, `omega` / `gamma` | 0.08 / 0.045 |

The receipt keeps OLS errors, window and cadence sensitivity, seed spans and
refinement changes separate. Three seeds do not give confidence intervals for
correlated PIC noise, and the cadence and phase-step checks cannot by themselves
rule out all aliasing or finite-particle recurrence.

### Choice of load

The first hosted run used 24 × 24 cells for three by four wavelengths and 128
equal-weight velocities. It [failed 123 of 320 checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50443741686).
A linear model of the same velocity streams, which reads no production output,
separates two causes. Few streams lie near the resonant speed of 3.4 thermal
speeds, so the wave regrows by `t = 24–28` instead of damping. Deposition and
gathering on eight cells per wavelength also lower the frequency by 8.2%.

Shifted Hammersley velocities with importance weights and 16 cells per
wavelength removed both. In the [next hosted run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50451723042)
26 of 28 profiles finished before the time limit. Frequency was within 2.9% and
damping within 38.1% of the reference, and every seed span and paired change that
could be formed was inside its limit. Every profile failed the electric
polarization check (1.07 to 2.11 against 0.60).

The linear model with the production grid and full fields gives 1.3 to 2.6 for
that load, from two causes. The displaced Maxwellian launched light waves near
`sqrt(1 + c^2 k^2) = 3.16`, and CIC deposition of randomly paired offsets added
noise to the transverse current. The present load cancels the first and reduces
the second. In the model, over ten seeds, both modes and both signs, the electric
polarization error is 0.28 to 0.37 and every fit, polarization and seed-span check
stays below 80% of its limit. The model omits the timestep and nonlinear effects.
The matrix and the gates are unchanged. With this load the [hosted run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50670168392/job/156352182076)
at `1e30f5e7` passed all 592 checks. Frequency was within 3.9% of the reference
(limit 8%) and damping within 33% (limit 50%). The electric and magnetic
polarization errors were at most 0.40 and 0.35 (limit 0.60).

## Evidence

- `continuation.csv` and `polarizations.csv`: the continuum branches,
  quadrature comparison and polarizations.
- One streamed raw CSV per profile, with the magnetic time offset explicit so
  the centering can be replayed.
- `fits.csv`: settings, signed fit outputs, quality and held-out measurements.
  `validation_summary.csv`: every gate, including a missing fit or seed ensemble.
- `provenance.toml`: runtime, threads, settings, source and environment hashes,
  progress, failures and final artifact hashes.

## Scope

There is no matched NHDS replay, tabulated independent complex root or external
kinetic time series for this parameter set.
[Case 27](../27_nhds_dispersion_comparison/README.md) uses a different
near-parallel whistler input. Mobile ions, mass-ratio scans, relativistic
kinetics and hardware/backend comparisons are outside this case. Status is
tracked under P25 in the [package status](../../docs/OPENCODE_PACKAGE_STATUS.md).
