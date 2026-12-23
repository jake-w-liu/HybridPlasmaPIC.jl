# Production electrostatic kinetic damping

This case evolves the periodic species-collection
[`ElectrostaticPIC`](../../src/models/electrostatic.jl) in 1D and measures
collisionless damping from its own Fourier histories. It covers two
families:

- **Langmuir Landau damping.** Kinetic Maxwellian electrons move over a
  fixed uniform ion charge density of 1 at `k*lambda_De = 0.4` and `0.5`.
- **Ion-acoustic damping with mobile ions.** Maxwellian electrons and
  Maxwellian ions use `Ti/Te = 0.1` at `k*lambda_De = 0.3`. The ion mass is
  `M = 25` or `100`, which scans the electron Landau contribution. The weights
  of both species add up to the same charge, so `neutrality = :require`
  passes without a background.

The case is not run by default. Run it in a fresh Julia process with the
validation environment:

```sh
julia --startup-file=no --project=validation \
  validation/37_production_electrostatic_kinetic_damping/run.jl \
  --artifact-dir /path/to/artifacts
```

`validation/run_validation.jl --case 37_production_electrostatic_kinetic_damping`
also runs it, followed by [`plot.jl`](plot.jl) unless `--no-plots` is given.
Every attempt writes its evidence into a new `run_<UTC time>_<suffix>`
subdirectory of the artifact directory, so repeated runs, including runs
after a failure, never reuse or overwrite earlier evidence. The shared
runners delete only top-level `*.csv` and `*.pdf` files of a case directory,
so they never reach these subdirectories.

## Units and signal

`epsilon0 = 1`. Electron density, charge magnitude, mass and one-axis
thermal speed are 1, so `omega_pe = lambda_De = 1`. Ions have `q = +1`,
mass `M`, density 1 and thermal speed `sqrt(Ti/M)`. The box length is
`20*pi`, so mode `m` has `k = m/10`. Waves follow
`exp(i*k*x - i*omega*t)` and `gamma = Im(omega)`.

The measured signal is `c_m = (2/n) * mode_amplitude(E_x, m)`. The charge
coefficient is `rho_m = -(2/n) * mode_amplitude(ne, m)`, and `c_2m` is the
second harmonic.

## Independent reference

For species `s`, the susceptibility is

```text
chi_s(omega) = omega_ps^2/(k*v_s)^2 * (1 + i*omega*G_s(omega)),
G_s(omega)   = integral_0^inf exp(i*omega*t - (k*v_s*t)^2/2) dt.
```

This equals `1 + zeta*Z(zeta)` with `zeta = omega/(sqrt(2)*k*v_s)`, and the
Gaussian keeps it valid at damped poles. `G_s` and `dG_s/domega` use two
panel Gauss-Legendre rules in `u = k*v_s*t`: `(12, 12, 12)` and
`(16, 24, 16)` as (cutoff, panels, order). Each rule finds roots of
`D = 1 + sum(chi_s)` with Newton steps. A step is halved up to eight times
and accepted only if it lowers `|D|` and stays inside a branch box:

- Langmuir: `0.8 < Re < 2` and `-0.5 < Im < 0`. The root is continued in
  `k` from 0.2, starting from `sqrt(1 + 3k^2) - 1e-4i`, in 16 equal steps.
- Ion acoustic: `0 < Re < 3*k*c_s` and `-Re < Im < 0`, with
  `c_s = sqrt((1 + 3Ti/Te)/M)`. The root is continued geometrically in
  `Ti/Te` from 0.01, starting from `k*c_s/sqrt(1 + k^2) - 1e-3i`, in 16
  steps.

Every step must move the root by less than a quarter of its seed. The two
rules must agree to `5e-10*|omega|` at the target. The `|D|/scale`
residual must be at most `1e-9`, where `scale = 1 + sum(omega_ps^2/(k*v_s)^2)`.
The Gaussian tail bound
`exp(-u_c^2/2 + beta*u_c) * (1 + |omega|/(k*v_s)) / (u_c - beta)`, with
`beta = max(0, -Im omega)/(k*v_s)`, must be at most `1e-13`. The
backward pole is `-conj(omega)`, and its residual is checked separately.

[`electrostatic_kinetic_damping.jl`](../test/electrostatic_kinetic_damping.jl)
checks the quadrature against an independent 256-bit series for `Z`. It
also checks the identity `Z' = -2(1 + zeta*Z)`, the cold limit, the
weak-damping Langmuir asymptote at `k = 0.2`, mirror symmetry, the quiet
load, its projection on one pole and the extraction path.

## Initialization and quiet load

A damped wave is no eigenfunction of the particles, so any load also excites
other roots and a ballistic response. The load displaces species `s` by
`xi_s = i*dn_s/(k*n_s)` and adds the drift `u_s = a_s*v_s`. Such a load puts

```text
N(omega) = sum_s q_s * integral (dn_s + a_s*v/v_s) f_s/(omega - k*v) dv
```

into the residue of each root. The amplitudes are chosen so that `N` vanishes
at the root of the opposite direction. For ion-acoustic waves it also
vanishes at both Langmuir roots of the same plasma. The electrons (Langmuir)
or the ions (ion acoustic) have `|dn| = amplitude`, and Gauss' law gives the
field amplitude `E`. The remaining roots and the ballistic response decay
before the fit window opens. `init_espic!` computes the initial field from
the charge actually deposited.

Each species consists of beams whose velocities form one uniform lattice from
`-7*v_s` to `7*v_s`, with Gaussian weights. A beam has one marker in every
cell. This choice removes three disturbances that grow over a long run:

- **Marker noise.** Free streaming turns a load of scattered velocities into
  random noise. Beams on a uniform lattice return to order after the
  recurrence time and stay quiet until then. A gap in the lattice, such as
  the one between two mirrored halves, disturbs ion-acoustic waves because
  their phase speed is close to zero.
- **Grid noise.** Each beam has its own random position within a cell. With
  one common position all beams would cross the edges of the cells together.
  Cubic (`PCS`) markers make each crossing smooth.
- **Beam instability.** Beams at the distance `dv` amplify roundoff at a rate
  near `k*dv`, so the number of beams follows from the length of the run.

The seed shifts the lattice and draws the positions of the beams.

## Frozen profiles

| Family | n | dt | beams (electrons, ions) | amplitude | fit window | cadences |
| --- | --- | --- | --- | --- | --- | --- |
| Langmuir, m = 4, 5 | 64 | 1/16 | 1024 | 1e-3 | [6, 22] | 1/8, 1/2 |
| Ion acoustic, M = 25 | 192 | 1/2 | 3072, 512 | 1e-4 | [160, 360] | 1, 8 |
| Ion acoustic, M = 100 | 192 | 1/2 | 6144, 1024 | 2.5e-5 | [320, 720] | 1, 8 |

Both signs of each branch run baseline seeds 37101, 37103 and 37107. Each
also runs one paired profile on seed 37101 for each refinement: `n`
doubled, `dt` halved, beams doubled, or amplitude halved. The window
starts after `2.4/k` for Langmuir and after `3/(k*v_i)` for ion acoustic,
which skips the ballistic transient, and the run ends with the window. The
amplitude of ion-acoustic waves scales with `1/M`. The bounce frequency of
trapped electrons then stays in proportion to the frequency of the wave. The
timestep must divide the duration, both cadences and the window exactly. Time
is counted as `step*dt`.

## Fit and gates

The shared fitter receives only the measured `c_m` in the frozen window,
at the dense cadence and at its coarse subsample. No theory value enters
the fit or picks its window. The limits are fixed in [`run.jl`](run.jl):

| Gate | Limit |
| --- | --- |
| Frequency error / `|omega_r|` | 0.05 Langmuir, 0.08 ion acoustic |
| Damping error / `|gamma|` | 0.35 Langmuir, 0.5 ion acoustic |
| Phase and log-amplitude residual RMS | 0.25 |
| Half-window difference | `0.1*|omega_r|`, `0.5*|gamma|` |
| Dense minus coarse omega and gamma | `0.02*|omega_r|` |
| Largest coarse phase step | `pi/3` |
| Periods in window | at least 2 |
| `max|i*k*c_m - rho_m| / (k*|E|)` (solver consistency) | `1e-8` |
| Second harmonic over RMS signal | 0.2 |
| Smallest `|c_m|/|E|` | at least 0.005 |
| Window end / recurrence time | at most 0.25 |
| Seed span and paired refinement change | omega `0.06*|omega_r|`, gamma `0.04*|omega_r|` |
| Mass-ratio trend (ion acoustic) | sign of the `gamma/|omega|` difference between M = 25 and 100 matches the reference |

The recurrence time is `2*pi/(k*dv)`. Here `dv` is the distance of the beams
of the species with the widest lattice. This gate guards against
free-streaming recurrence and is not a fit input. The Gauss row is
a solver-consistency check, not held-out physics evidence: `E` is the
spectral Poisson solve of the same published `ne`, so `i*k*c_m = rho_m` up
to roundoff for any particle state. The second harmonic and the signal floor
are the observables left out of the fit. A fit that the
shared fitter rejects is recorded as a failed `fit_available` metric with
its message, and the run continues.

## Evidence

All files below are in the run subdirectory of the attempt. After an
attempt reaches `pass` or `fail`, the case directory file
`*_latest_run.txt` names that subdirectory, and `plot.jl` plots it. An
attempt that ends in `error` keeps its subdirectory but does not update this
file. The `artifact` column of the summary gives `<run>/<file>`.

- `*_continuation.csv` and `*_poles.csv` hold both continuation paths,
  the residuals and tail bounds, and the per-species initialization
  moments.
- Each profile streams a raw CSV with time, `c_m`, `rho_m` and `c_2m`.
- `*_fits.csv` holds settings, signed fits, diagnostics and held-out
  observables. It is rewritten after every profile.
- `*_provenance.toml` records the runtime, source and environment
  SHA-256, profiles, gates, physical units, reference summaries and fit
  failures. Artifact hashes are rewritten after every profile. The status
  goes from `running` to `pass`, `fail` or `error`.

## Results

[All 964 checks passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51239939802/job/158282255332) at `012ae13b` on Julia 1.13.5. The largest
errors over both signs, all seeds and all refinements are:

| Family | Frequency | Damping | Limits |
| --- | ---: | ---: | --- |
| Langmuir | 2.2% | 9.4% | 5% and 35% |
| Langmuir, doubled grid | 0.6% | 2.3% | 5% and 35% |
| Ion acoustic | 0.06% | 0.17% | 8% and 50% |

The error of the Langmuir waves comes from the grid: halving `dt`, doubling the
beams or halving the amplitude changes a root by less than 0.06% of the
frequency. An earlier load lost its order before the fit windows opened.
[VALID-037](../../docs/DEEP_DEBUG_TRACKER.md#open-defects) records that failure.
No tabulated or external kinetic root is frozen for these parameters.
