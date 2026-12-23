# Production electromagnetic whistler damping with mobile ions

This opt-in case evolves a parallel, circularly polarized electron whistler
through the periodic 1D3V collection [EMPIC solver](../../src/models/empic_collection.jl).
Both populations evolve. The particle load represents the longitudinal
Maxwellian and matches the transverse thermal second moments. The
baseline cases use ion-to-electron mass ratios 16 and 64 and equal
temperature. The speed of light, guide field, both initial species
densities, electron mass, and electron charge magnitude are one. The
electron one-axis thermal speed is `1/16`. The box has length `π` and
the primary mode has `k=2`.

```sh
julia --startup-file=no --project=validation validation/run_validation.jl \
  --case 39_production_mobile_whistler --no-plots --artifact-dir /path/to/artifacts
```

The validation environment must be instantiated. The case creates a
fresh attempt for each run. The suite can also generate frequency and
damping overlays using the shared [plotting environment](../README.md#plotting).

## Independent continuum reference

Use `exp(i k x−i ω t)`, `F₊=F_y+i F_z`, and a positive x-directed
guide field. The signed cyclotron frequency of species `s` is
`Ω_s=q_s B₀/m_s`. Isotropic equilibrium makes the magnetic
perturbation orthogonal to the equilibrium velocity gradient. Integrating
the linear electric forcing backwards along the unperturbed particle
orbit and averaging over the Maxwellian gives the scalar conductivity
`Σ_s ω_ps² G_s`, where

```text
G_s = integral_0^infinity exp(i*(omega-Omega_s)*t - (k*sigma_s*t)^2/2) dt
D   = omega^2 - (k*c)^2 + i*omega*sum_s(omega_ps^2*G_s)
```

The Gaussian integral continues directly to damped complex frequencies.
The independent [reference](reference.jl) tracks the negative-frequency
pole from the cold electron branch by increasing the electron thermal
width from half to its full value with the ions live throughout. The two
panelled Gauss–Legendre rules must agree along the continuation. The code
also checks a normalized dispersion residual, the Gaussian tail, and
consistency of the species currents with the Maxwell polarization. It
writes both paths and the final roots. With this convention, the
damped branch has `Re(ω)<0` and `Im(ω)<0`. Faraday and Ampère give
`E₊/B₊=−i ω/k` and `J₊/B₊=(ω²−k²c²)/k`.

## Production histories and uncertainty

The seed amplitude is `2^-10`. The fields use the continuum
polarization, and each species gets its predicted transverse mean
velocity. The distribution uses mirrored, seeded longitudinal Gaussian
quadrature, four transverse points that preserve the isotropic thermal
second moments, and paired species weights. The launch matches the first
moments. It can also excite transients and other branches.

For each mass ratio the matrix has three baseline seeds (70101, 70103,
70107) and four refinements paired with seed 70101. The baseline uses
24 cells, step `1/64`, and 48 longitudinal velocity nodes per cell and
species. Refinements double cells, halve the step, double velocity
nodes, or halve the amplitude, one change per run. The solver evolves
through time 48. The fit uses only centered measured `B₊` on the
fixed window `[12,44]` at cadence `1/8`, with a `1/4` cadence
comparison. Centering uses the raw half-time `B`, the measured
integer-time `E`, and the preceding Faraday half interval. Held-out
current uses the raw `B` at the same half-time as the deposited `J`.

The fixed gates in [run.jl](run.jl) check signed frequency and damping,
signal floor, oscillations, damping e-folds, conditional fit errors,
window and cadence differences, opposite helicity, longitudinal leakage,
harmonics, Gauss residual, charge accounting, and energy drift. Energy
drift is normalized by initial particle kinetic energy. The longitudinal
velocity gap gives a ballistic spacing diagnostic. It does not certify
the absence of particle recurrence. Seed spans measure sensitivity to
the finite velocity quadrature. Paired refinements measure the four
independent resolution and amplitude sensitivities. These measures and
reference quadrature differences are recorded separately from conditional
OLS standard errors.

The attempt keeps the streamed raw histories, reference paths, fits,
seed ensembles, gate results, source and environment hashes, and any
failed profile or fit. All fixed gates passed on the [hosted run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50446119902)
at `04cefe75`.

## Matched NHDS comparison

```sh
julia --startup-file=no --project=validation validation/39_production_mobile_whistler/nhds.jl \
  --artifact-dir /path/to/nhds-attempts
```

The [comparison](nhds.jl) runs the production matrix, fits its histories,
then invokes the verified [case 27 build](../reference_provenance.jl).
It requires Git, make and a Fortran compiler. It writes new decks for each
mass ratio `M`. The NHDS input uses `k dᵢ = 2√M`, `v_A/c = 1/√M`,
`m_e/m_i = 1/M` and both parallel betas equal to `1/128`. Multiplying
the complex output by `Ωᵢ = 1/M` gives simulation units. The cold root
initializes the search. The measured histories never enter that search.

The [pinned warm susceptibility](https://github.com/danielver02/NHDS/blob/43e1b8bad58af757d77a5840dbe9949b9dcd281e/src/suscep.f90#L120-L145)
divides by terms proportional to `k_perp²`. At fixed wavenumber the scan
uses 0.1°, 0.05° and 0.025°. It checks the signed pole, the determinant,
`Ey/Ex ≈ −i` and the longitudinal fraction at each tilt. Two successive
angle pairs remove the leading quadratic tilt correction. Their complex
difference must stay within `1e-6`. The finer parallel estimate must
agree with the continuum root within `1e-5`. Every available production
fit must meet the same relative frequency and damping limits as in case
39. Missing fits still fail the campaign.

Each attempt keeps the build receipt, decks, angle lists, NHDS log, raw
wave rows, parallel estimates and comparison metrics. The angle difference
estimates sensitivity to extrapolation.
[All 32 comparison checks passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50446119902)
at `04cefe75`: production frequencies stayed within 0.9% of NHDS and damping
within 16%, and the angle pairs agreed to 4.3e-12.
