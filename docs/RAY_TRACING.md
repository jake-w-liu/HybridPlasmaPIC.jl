# Ray tracing

The package has two independent ray tracers:

- a WKB tracer for the hybrid (warm Hall-MHD) wave branches through a frozen
  analytic or grid medium, in the package's normalized units;
- `Raycon`, a Julia port of the RAYCON tokamak ray-tracing and mode-conversion
  code, with an optional WKB amplitude layer.

Both are diagnostics, not field solvers. They run on one rank on the CPU and
do not change a simulation state.

## Hybrid wave rays

All quantities use the `Ω_ci` normalization: length `d_i`, time `Ω_ci⁻¹`,
velocity `v_A`, `B` in `B0`, `n` in `n0`. With `u = ω²` the scalar dispersion
function is

```text
D(ω, k; n, B) = (u − A)(u² − P·u + Q) − R·u·(u − S)

A = k∥² v_A²      P = k²(v_A² + c_s²)    Q = k² k∥² v_A² c_s²
R = k² k∥² B²/n²  S = k² c_s²            v_A² = B²/n,  k∥² = (k·B)²/B²
c_s² = γe Te n^(γe−1) + γi Ti n^(γi−1)
```

Its three nonnegative roots in `u` are the slow, intermediate (shear Alfvén /
ion cyclotron) and fast (magnetosonic / whistler) branches at any angle,
including the Hall term. Branch labels follow local frequency order, so they
can swap physical identity at a degeneracy.

The frequency solver obtains the three frequencies as singular values,
with closed forms for cold and perpendicular waves. This keeps the
ion-cyclotron frequency resolved even when the whistler frequency is
much larger. At a specified frequency the inverse solver normalizes the
direction and solves for squared phase speeds. It checks each positive
candidate against the forward frequencies before returning a wavevector.

Pointwise functions (sound-speed keywords `Te=0.0, γe=1.0, Ti=0.0, γi=5/3`):

| Function | Returns |
| --- | --- |
| `hybrid_wave_dispersion(ω, k, n, B; ...)` | `D` |
| `hybrid_wave_frequencies(k, n, B; ...)` | `(ω_slow, ω_intermediate, ω_fast)` |
| `hybrid_wavenumbers(ω, khat, n, B; ...)` | all propagating `(; kmag, k, branch)` along `khat` at fixed `ω`, empty if evanescent |
| `wave_group_velocity(k, n, B; branch=:fast, ...)` | `(; vg, ω)` |

Map electron closures to keywords as `IsothermalElectrons(Te)` → `Te, γe=1`
and `PolytropicElectrons(pe0, n0, γ)` → `Te=pe0/n0^γ, γe=γ`. CGL electrons
have no scalar sound speed and are not supported.

Media (subtypes of `RayMedium`, with the same sound-speed keywords):

- `AnalyticRayMedium(nfun, Bfun; h=cbrt(eps()))`: `nfun(x, y, z) -> n` and
  `Bfun(x, y, z) -> (Bx, By, Bz)`. Gradients use central differences with step
  `h·max(1, |xᵢ|)`.
- `GridRayMedium(g::FourierGrid{D}, n, B)` for `D = 1, 2, 3`: copies a
  snapshot (for example the moment density and the `HybridFields` `B`),
  computes spectral gradients once, and CIC-interpolates with periodic wrap
  (node `i` at `(i−1)·dx`). Rays always carry 3-component `x` and `k`; the
  medium varies only along the grid axes.

```julia
med = AnalyticRayMedium((x, y, z) -> 1 + 0.1x, (x, y, z) -> (1.0, 0.0, 0.0); Te=0.1)
ray = trace_ray(med, (0.0, 0.0, 0.0), (0.5, 0.3, 0.0);
    branch=:fast, dt=0.01, nsteps=1000)   # Bmin=1e-8, residual_max=1e-2
```

`trace_ray` solves `ω` from `k0` on the chosen branch, holds it constant, and
integrates

```text
dx/dt = −(∂D/∂k)/(∂D/∂ω) = v_g,    dk/dt = (∂D/∂x)/(∂D/∂ω)
```

with fixed-step RK4. Derivatives of `D` use complex-step differentiation;
`∂D/∂x` follows from the medium gradients. The result is
`(; t, x, k, vg, residual, ω, branch, status)` with `3 × m` matrices. The
relative residual `|D|/scale` is the accuracy check: it is conserved by the
exact flow, so growth means `dt` is too large. `status` is `:ok` or the reason
for stopping early: `:nonfinite`, `:invalid_medium` (`n ≤ 0`, `|B| ≤ Bmin`,
or nonfinite), `:caustic` (`∂D/∂ω → 0`, where WKB fails) or `:residual`
(above `residual_max`). Launch with `-k0` to trace backward.

Not supported: time-dependent media, MPI or GPU media, following mode
conversion across a branch degeneracy (it is flagged as `:caustic`), and
amplitude or energy transport.

Source: [`src/diagnostics/ray_tracing.jl`](../src/diagnostics/ray_tracing.jl).
[`test/diagnostics/ray_tracing.jl`](../test/diagnostics/ray_tracing.jl) checks
the roots against an eigenvalue solver for the linear equations
([`test/oracles/hybrid_dispersion_oracle.jl`](../test/oracles/hybrid_dispersion_oracle.jl))
and against closed forms along and across the field, and the group velocity
against slopes of the frequency. Rays must stay straight in a uniform plasma,
keep their frequency in a plasma that varies in all directions, return when they
are reversed, and agree on grids with one, two and three dimensions.

## Raycon: tokamak mode conversion

`Raycon` (exported module, call as `Raycon.trace_rays` etc.) ports RAYCON
v7.0 (A. Jaun, A. N. Kaufman, E. R. Tracy, 2006, with S. Richardson's
modifications). References: Tracy, Kaufman & Jaun, Phys. Lett. A 290 (2001)
309; Jaun, Tracy & Kaufman, PPCF 49 (2007) 43; Tracy, Kaufman & Jaun, Phys.
Plasmas 14 (2007) 082102.

The model is a Solovev equilibrium (`SolovevEquilibrium`) with cold-plasma
dispersion `:cld2x2` or `:cld3x3`. The `:msw1x1` option permits evaluation
of the fast-wave estimate through `msw_dispersion`. Ray tracing requires
one of the two eigenvalue models. A zero-charge row in the standalone
problem contributes no electromagnetic response or absorption.
A species at zero density has no pole at its cyclotron frequency.
Temperatures must be nonnegative. Cold species do not absorb power.

The state is `z = (R, Z, kR, kZ)` with `kφ` held constant. On a regular
dispersion branch, `dx/dσ = ∂U/∂k` and `v_g = −(∂U/∂k)/(∂U/∂ω)`, so
`dt/dσ = −∂U/∂ω`. Attenuation uses the magnitude of that time increment.

```julia
units = Raycon.cmod_units()                # C-Mod reference scales
problem = Raycon.cmod_parameters(units)    # model=:cld2x2
result = Raycon.trace_rays(units, problem; s, theta, kr, kz, amplitude=true)
```

`trace_rays` keywords: `m=0.0`, `sigma_span=5e-2`, `max_conversions=3`,
`rtol=1e-6`, `atol=1e-7`, `amplitude=false`, `W0`, `lnE20=0.0`,
`phase0=0.0`, `damping=true`. It returns `(; rays, conversions)` plus
`amplitude` when requested. Each ray is `(; parent, sigma, y, status)`; each
conversion records a `RayconConversion` with `eta2`, `tau = exp(−π·eta2)` and
`beta`. At a conversion the transmitted ray is queued as a new ray and the
incident ray continues as the converted one. The transmitted point
must lie beyond the saddle on the line from the incoming point through
the saddle. A sign change in the determinant can mark a cyclotron
pole. The dimensionless eigenvalue at the transmitted point must
satisfy `|U| ≤ 1e-8`, as in the case 33 check. If either condition
fails the ray continues without splitting. Conversion analysis runs for
`:cld2x2` and `:cld3x3`.
An unchanged zero coordinate satisfies the saddle convergence test.
This permits a ray with `kφ = 0` to split while both `Z` and `kZ`
remain zero. The earlier test divided the change by zero and missed
such conversions.

For `:cld3x3` and for `:cld2x2` at `kφ = 0`, the two polarizations
come from the dominant eigenvectors by magnitude of the Hermitian
matrices in the crossing subspace. Each phase
makes the largest component of the physical conjugate polarization real
and positive. For circular polarization, components within 32 spacings
of the peak magnitude tie in frame order. This avoids a quarter-turn
phase jump when the two transverse magnitudes differ by rounding.
The previous fixed start for power iteration depended on
the choice of basis in the near-null subspace. At zero toroidal wave
number its residual could dominate the small vertical gradients in the
curvature match. At an exactly equatorial saddle the two vertical
derivatives vanish by reflection symmetry. The matching equations are
then degenerate and Raycon carries the incoming focusing tensor through
the conversion. This prescription need not equal an off-plane limit.
Feedback restore can replay the earlier rules for an
entire recorded map and power partition. See the
[midplane and basis checks](../benchmark/measurements/ray_branch_2026_12_28/poles/midplane/README.md)
and the [equatorial convergence and replay study](../benchmark/measurements/ray_monitor_2026_12_28/README.md).

The conversion amplitude has squared magnitude `−expm1(−2π·eta2)`.
The phase uses the imaginary part of the complex log gamma function.
This preserves the converted wave when transmission rounds to zero.

The launch point must have positive major radius. The launch search
keeps the specified poloidal mode and requires `kρ ≤ 0`. This condition
selects the radial wave vector. To determine the direction of energy
propagation, evaluate the group velocity on that branch.
The eigenvalue closest to zero can jump between two nonzero values
of opposite sign. At large refractive index the longitudinal eigenvalue
can also round to zero. The launch checks the determinant with the
highest vacuum powers cancelled analytically, as well as the eigenvalue.
The solver first refines an inaccurate inward root if the determinant
changes sign within a small neighborhood. When the direction or
dispersion check still fails, or the initial search cannot bracket
an eigenvalue zero, the search brackets a root of the
determinant between the more negative trial wave number and zero.
If that interval fails to bracket a root or the new residual is too
large, the launch fails. Other branches may exist outside this interval.

Units: the methods that take `PlasmaUnits` first (`RayconProblem`,
`cmod_parameters`, `launch_ray`, `integrate_ray`, `integrate_ray_amplitude`,
`antenna_focusing`, `trace_rays`) use `d_i`, `1/d_i`, `Ω_ci`, `B0`, `n0` and
`m_i v_A²`, with the package CODATA constants. Calls without `PlasmaUnits` run
the SI engine (m, T, rad/s, keV) with the upstream constants
`RayconConstants()`. The normalized layer is an exact rescaling of the SI one;
pass `cnst = RayconConstants()` for upstream-constant parity (about `1e-5`
relative shift). Normalized species masses are multiples of `units.mi`
even with explicit constants. For example, a unit-mass ion with
`units.mi = 2cnst.mp` has mass number 2 in the SI engine.
When the mass references differ, Raycon rounds
`amass[k] * units.mi / cnst.mp` once to Float64. Older normalized
constructors rounded the ratio first. If this changes a saved
feedback configuration, use the recorded SI mass numbers with
the SI constructor to restore its original problem.
For an event returned by `integrate_ray(units, ...)`, `zdot` and `zddot`
are the first and second derivatives of that normalized state with respect
to the same ray parameter σ. Earlier versions left these vectors in SI
units. The two vectors are empty when there is no conversion event.
For `integrate_ray_amplitude(units, ...)`, set `wmax_x` in the same units
as the initial focusing tensor (1/d_i²) and `wmax_k` in those of its
inverse (d_i²). Omitted thresholds keep the SI defaults of 3000 m⁻²
and 0.01 m².

Differences from the MATLAB original:

- no globals or GUI; explicit problem and result structs;
- flux-surface root finding by Brent's method to `1e-12` (upstream `1e-4`);
- a Dormand–Prince 4(5) integrator with upstream tolerances. At zero
  toroidal wave number the solver brackets a minimum using the slope
  of the conversion monitor. It subdivides early brackets to retain
  15 incoming samples. At the minimum the Hamiltonian gradient and
  Hessian give the velocity and acceleration. Within a few rounding
  errors of the minimum, absolute monitor samples can reverse order.
  Raycon then integrates the slope outward on both sides and requires
  a rise at every subsequent stage and in both embedded formulas.
  Each restarted branch waits for its monitor to rise before a new
  descent can trigger a split. For a short interval after conversion,
  the default first step can increase to clear the step floor at the
  current σ. A split at the final sample carries both outgoing powers
  even if the converted branch takes no further step. [Eight short
  rays](../benchmark/measurements/ray_monitor_2026_12_28/intervals/README.md) test the two dispersion models and four
  lengths of the final interval.
  For nonzero toroidal wave number the paper comparisons use the
  sampled minimum after the warmup and divided differences. The
  accepted step sequence can still affect which minimum they find.
  The magnetic geometry evaluates the sine at the inner midplane as
  zero. This keeps the parallel wave number zero on an exactly
  equatorial, perpendicular ray as it passes to smaller radii.
  For `kφ = m = 0`, a launch angle equal to a whole multiple of the
  Float64 value of π in [−2π, 2π] starts at exactly `Z = 0`. This avoids a
  false Doppler width at the next cyclotron crossing.
- analytic field-magnitude derivatives instead of finite differences;
- a circular-basis evaluation of the finite cold-plasma eigenvalue and its
  derivatives close to a cyclotron pole, described below. Close to
  the magnetic axis the perpendicular basis rotates on the scale of
  the minor radius. Raycon also tries this invariant formula there,
  with the field direction differentiated in cylindrical coordinates.
  This avoids cancellation between large second derivatives. The
  flux-coordinate basis remains undefined on the axis itself.
- after `max_conversions` the ray keeps tracing without further conversion
  detection (upstream stops it);
- upstream bugs fixed: the sign of `∂D12/∂ω`, `∂D13/∂ω`, `∂D23/∂ω`, and the
  swapped `∂²/∂kz²` and `∂²/∂kr∂kz` off-diagonal expressions;
- `:cld3x3` conversion uses exact determinant derivatives and Tracy–Kaufman
  near-null-subspace coupling. At perpendicular incidence the electrostatic
  component decouples from the transverse tensor. The full determinant
  still contains the varying factor `N⊥² − P`, so its saddle and conversion
  coefficients can differ from those of `:cld2x2`.
- the amplitude layer, disabled upstream, is completed: Riccati focusing
  tensor, `lnE²` and eikonal phase, Maslov switching at caustics, cyclotron
  (fundamental and second harmonic) and Landau/TTMP damping with per-species
  deposition, and conversion amplitude bookkeeping. The `kφ` phase term is kept in both
  representations. The inverse transform uses the opposite signature of
  the stored inverse tensor, so switching to wave number space and back
  without crossing a focus preserves the phase.
  Each damped segment advances the log of its power fraction and the
  deposited fractions from a unit launch. The output restores the
  segment's original power scale. A positive dose can be resolved even
  when the absolute `lnP` samples round to the same number.
  The two embedded integrators can miss the same narrow absorption peak.
  A damped step that crosses a warm ion's fundamental or second harmonic
  must end and start within one local Doppler width `|k∥| vth` of that
  resonance. The solver halves the step and retries if the crossing is
  too wide or if the quadrature would increase the tube power.
  A ray that grazes a resonance can leave the detuning on the same
  side at both endpoints. A reversal of `dB/dσ` toward the resonance
  triggers a second check. The step times the larger endpoint slope of
  the harmonic frequency estimates its excursion. If the estimate can
  bring the ray within seven Doppler widths, the step is halved until
  the excursion is within one width or the turn is no longer close.
  This local estimate cannot detect every interior extremum, especially
  if the field turns more than once within the proposed step.
  An anisotropic front can exceed both Maslov thresholds. After the
  launch step, a switch must reduce the norm divided by its own
  threshold. For a two-dimensional tensor the inverse has Frobenius
  norm `‖W‖/|det W|`. This comparison prevents repeated changes of
  representation while one direction focuses and the other spreads.
  A ray that reaches the switch limit keeps its last
  accepted sample and deposition in its current representation. It stops
  as `:absorbed` when the remaining power fraction is at most `eps()`
  and as `:caustic_failure` otherwise.

Upstream quirks kept for parity: the temperature profile exponent uses `nb`
instead of `tb`, and the conversion (`dispertok`) chain has no field-curvature
terms and omits second derivatives of `(s, θ)`. The exact eigenvalue tracing
path includes them.

The deposition formulas follow the upstream draft model. In the
right-handed frame `(e_n, e_b, e_p)`, the parallel axis `e_p` points
along `(ψ_Z/R, B₀R₀/R, −ψ_R/R)` and `e_b = e_p × e_n`. The draft
cyclotron factor is `|E_n − i E_b|²`. For positive ions the singular
part of the cold transverse matrix near the fundamental instead has
eigenvector proportional to `(1, −i)`, whose Hermitian projection
uses `E_n + i E_b`. This distinction matters when interpreting
the draft absorption as a model of cyclotron heating. A
[separate SI calculation](../benchmark/measurements/raycon_m063_2026_12_27/README.md)
checks absorption in the specified annulus example. The
[small-depth tests](../benchmark/measurements/raycon_power_2026_12_28/README.md)
separate launch power from attenuation. Experimental validation of
the damping model remains open.

### The finite branch near a cyclotron pole

Let `Ω` be a signed species cyclotron frequency, `s = sign(Ω)` and
`δ = ω − sΩ`. In a circular basis the two diagonal entries of the cold
transverse matrix are `X − F` and `X − G`, with `A = N⊥²/2`,
`X = N∥² + A`, `F = S − sD` and `G = S + sD`. The off-diagonal magnitude
is `A`. Near an isolated resonance, `F` stays finite and `G` diverges.
The finite eigenvalue is

```text
r = δ / [δ(F − G)]
U = X − F − 2A²r / (1 + √(1 + 4A²r²))
```

Raycon cancels `δ` against the resonant denominator for every species
sharing the pole before taking derivatives. This avoids subtracting
terms of order `δ⁻⁴` in the determinant Hessian. The switch applies at
`|δ|/ω < 1/128` when the circular splitting is at least `A` and the
finite eigenvalue is closest to zero.

For `:cld3x3`, put `d = X − F − U` and `y = 2A − P − U`. Rotating
the first transverse axis along `k⊥` and multiplying the characteristic
determinant by `r` gives

```text
r det(DD − U I) = y [d + r(d² − A²)] − A N∥² [1 + 2r(d + A)].
```

The last term retains longitudinal coupling. Near the same isolated
pole Raycon starts from the closest Hermitian eigenvalue and applies
Newton iteration to this regular equation, including the mixed
derivatives. The original Stix tensor must still be representable
at each sampled point. Its value at the exact pole is singular.

The [derivative tests](../test/raycon/raycon.jl) construct the Solovev
field directly in cylindrical coordinates and difference the original
Stix eigenvalue at 256-bit precision. They check both sides of the
deuterium resonance, both charge signs and coincident species.
The [coupled feedback run](RAYCON_ANNULUS_HEATING.md#refining-electron-feedback)
traces across that resonance.

Tests: [`test/raycon/raycon.jl`](../test/raycon/raycon.jl)
compares against MATLAB reference data
([`test/reference/raycon_reference.json`](../test/reference/raycon_reference.json),
generated by [`tools/raycon_reference.m`](../tools/raycon_reference.m)) and
against finite differences and the tangent map of neighbouring rays. It also checks
that all rays together keep the launched power, that the normalized interface
equals the rescaled SI results, and that the `:cld3x3` conversion stays near the
`:cld2x2` one. Paper-figure validation is in
[case 33](../validation/33_raycon_paper_validation/README.md). The annular
hybrid heating source built from Raycon deposition is described in
[RAYCON_ANNULUS_HEATING.md](RAYCON_ANNULUS_HEATING.md).
