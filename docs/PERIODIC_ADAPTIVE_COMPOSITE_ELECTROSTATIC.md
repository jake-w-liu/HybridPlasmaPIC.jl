# Periodic adaptive Cartesian electrostatic PIC

The periodic mode of `AdaptiveCompositeElectrostaticPIC` is a serial CPU
2D3V/3D3V electrostatic PIC model on an all-axis torus. It shares the Cartesian
hierarchy, physical clouds, Q1 field, KDK stepping, adaptation, energy
accounting and restart code with
[the grounded family](ADAPTIVE_COMPOSITE_ELECTROSTATIC.md). Units are ε₀ = 1
(per unit omitted length in D2). All three velocity components carry kinetic
energy; in D2 the third is unforced.

## Use and physical source

```julia
using HybridPlasmaPIC
T = Float64
mesh = CartesianAMRHierarchy((2, 2), (T(4), T(4)); periodic = true)
a = ParticleSet{2,T}(1; q = T(1), m = T(2))
b = ParticleSet{2,T}(1; q = T(-0.5), m = T(3))
a.x[1][1], a.x[2][1], a.weight[1] = T(0.25), T(0.375), T(1.25)
b.x[1][1], b.x[2][1], b.weight[1] = T(2.75), T(3.25), T(2.5)
species = [a, b, ParticleSet{2,T}(0)]
st = AdaptiveCompositeElectrostaticPIC(mesh, species;
    clouds = (YeeTriangularCloud(0.625), YeeTriangularCloud(0.5f0)))
init!(st, species)
step!(st, species, T(1/32))
adapt!(st, species; refine_threshold = T(0.02),
    coarsen_threshold = T(0.005), max_level = 2, buffer = 1)
diag = composite_electrostatic_diagnostics(st, species)
```

Positions are half-open `[0, L)` on every axis; a seam is part of the domain,
not a wall. The constructor also takes `background_charge` (default 0),
`periodic_neutrality` and the solver controls `rtol`, `atol`, `maxiter`.

The net charge must vanish because a periodic Poisson problem has no solution
otherwise:

- `periodic_neutrality = :require` (default) admits only an exactly zero sum of
  particle and declared background charge.
- `:neutralize` adds the uniform immobile charge `-declared_net_charge` (an exact
  rational density) and deposits it through the actual leaf volumes. Weights
  are unchanged. `inventory.declared_background`, `inventory.neutralizing_charge`,
  `inventory.background` and `background_density` report the declared, added
  and combined source.

The same policy applies to a
[Neumann or mixed periodic/Neumann box without grounded faces](ADAPTIVE_COMPOSITE_ELECTROSTATIC.md#homogeneous-neumann-faces).
`:neutralize` is rejected on a mesh with a grounded face. Sources stay fixed
between initializations.

The self-field is `E = -grad(phi)` for a periodic potential, so its harmonic
(mean) part is zero. There is no conductor reaction or electrode in this mode.

## Prescribed harmonic field

A periodic potential cannot represent a uniform field along a wrapped axis,
such as the field of an inductive loop voltage. Pass
`harmonic_field = (E1, E2[, E3])` to prescribe a fixed uniform field `E_h` on a box
without grounded faces (a torus, or periodic axes combined with Neumann axes):

```julia
st = AdaptiveCompositeElectrostaticPIC(mesh, species; clouds,
    harmonic_field = (T(0.25), zero(T)))
```

The total field is `E = -grad(phi) + E_h`. Since `div(E_h) = 0`, the Poisson
source, solve and gauge are unchanged. Admission rejects a nonzero component
that rounds to zero in `T`, a nonzero component on a Neumann axis, a mesh with a
grounded axis, non-unit relative permittivity and a nonzero `neumann_flux`. While
`E_h` is active, `set_neumann_flux!`, `set_electrostatic_boundary_profiles!` and
`set_dielectric_permittivity!` reject any change. An all-zero tuple or `nothing`
gives the ordinary model and checkpoint.

Both half-kicks add `E_h` to the gathered self-field, and the kick power `W_F`
includes it. The harmonic work of a step is the exact path integral along the
represented lifted segment:

```text
W_h = sum_p q_p w_p E_h . (Q(x_new) + winding Q(L) - Q(x_old))
```

The step identities become `D_trajectory = W_F - W_rho - W_h` and
`D_total = ΔU + ΔK - W_h`, and the cumulative ledger is
`H - H0 - W_h,cum = physical_defect + mesh_work`, where `H` keeps the
self-field energy `U`. Regrid does not change `W_h,cum`.

The `harmonic` diagnostic reports `field`, `field_energy = |E_h|² V/2`,
`cross_energy = V E_h · mean(-grad phi)` (required to be exactly zero),
`last_work` and `cumulative_work`. `E_mean`, `field_energy` and
`harmonic_mean_field` remain self-field quantities, while
`composite_electric_field` and `patch_electric_field` return the total field.
Checkpoints use `:harmonic_adaptive_composite_es` schema 20, binding `E_h` in the
configuration and adding `harmonic_work` to the phase. A target with a
different or absent `E_h` rejects the file.

### Time-profiled harmonic field

Pass vector fields at strictly increasing, nonnegative times for a
piecewise-linear profile. The field is zero outside the knot range.
Each sample obeys the same periodic-axis and material restrictions as
the constant field.

```julia
st = AdaptiveCompositeElectrostaticPIC(mesh, species; clouds,
    harmonic_field = (times = (0, 1//2, 1),
                      fields = ((0, 0), (2, 0), (2, 0))))
```

The source uses the exact fixed-step clock `t = step * Q(h)`, where `Q(h)`
is the represented step interval as a rational. Over a step of length
`h`, the harmonic impulses in the two kicks are

```text
I_first  = ∫₀ʰ (1 − s/h) E_h(t+s) ds
I_second = ∫₀ʰ (s/h) E_h(t+s) ds
```

Both weights are nonnegative on the interval and sum to one. The
source-only displacement is `h*(q/m)*I_first`, and its velocity change is
`(q/m)*(I_first + I_second)`, before particle rounding.
For the example over `h=1`, the x integrals are `7/12` and `11/12`.
A constant profile over the interval gives `h E_h/2` in each kick.

Path work substitutes the exact interval mean
`(I_first + I_second)/h` for `E_h` in the constant-field formula. This
integrates over the represented straight lifted path. The trajectory
defect retains its difference from the actual kick and source works.
The diagnostic and field queries sample the instantaneous field at the
completed source time, and the diagnostic reports that exact `source_time`.
The external field's instantaneous energy stays outside the particle and
self-field ledger. A zero step leaves the clock and ledger unchanged.

Schema 21 uses `:profiled_harmonic_adaptive_composite_es` and binds the
represented knots and field samples. Restore recomputes the most recent
interval's work from its saved step and path, including the retained
pre-regrid receipt. Regrid keeps the waveform, source clock and cumulative
work.

## Seams, fixed clouds and the composite field

The dyadic forest keeps 2:1 face, edge and corner balance across opposite
periodic images. Seam vertices are identified before hanging-node elimination,
so a fine vertex can be constrained by its opposite coarse trace.

The triangular cloud keeps each axis's positive width and may cross several
seams or be wider than the period. Periodic image sums are formed exactly in
integer bands of polynomial degree at most 3 (at most four primitive
evaluations per band), with no loop over images.

Charge and force use the same constrained periodic Q1 basis; force uses the
full gradient of the represented potential. The constant nullspace is fixed by
setting the origin master potential to zero (a gauge, not an electrode). The
scaled Jacobi CG solve admits the residual at every master, including the gauge
row, against `atol + rtol*maxabs(full_nodal_source)`. No mean subtraction or
relaxed tolerance is used.

Diagnostics: `full_gauss_residual`, `gauge_master` and `gauge_residual` describe
the weak Galerkin constraint; `harmonic_mean_field` is the mean gradient;
`seam_normal_flux_jumps` reports normal-field jumps across seams (Q1 normal E
can jump, so weak Gauss is not a strong finite-volume law). Field energy is
`phi' A phi / 2`. `composite_electric_field(st, x)` wraps query points onto the
torus; `patch_electric_field` is a volume-mean view.

## Actual lifted motion and work

Synchronous KDK uses the original-factor half-kicks. The periodic drift forms
`ideal = Q(old_x) + Q(h) Q(vhalf)`, wraps it, rounds the endpoint to `T`, and
records the represented lift `Q(new_wrapped_x) + winding Q(L)` and its difference
from `ideal`. Multi-period transport is allowed within checked event and range
limits; the lifted segment is split at tile boundaries and routed through the
tree. Identical wrapped endpoints do not erase completed periods (this is not a
minimum-image path). An endpoint that rounds to `L` folds to 0 with the matching
winding.

The `transport` record holds, per population, `old_positions`, `half_velocity`,
BigInt `winding`, the exact `defect` and `tiles_before`/`tiles_after`, aligned with
`last_step_report.crossings`. It describes the last step only.

The signed work receipts are `W_rho = -ubar'(b1 - b0)`, the half-kick power
`W_F`, `D_field = ΔU + W_rho`, `D_kick = ΔK - W_F`, `D_trajectory = W_F - W_rho`
and `D_total = ΔU + ΔK`. Seam crossing creates no fictitious work. Large or
underresolved steps can have large trajectory defects; the receipts measure
them and do not imply stability or conservation. The first positive `h` stays
fixed across steps and regrids.

## Adaptation, failure and restart

Adaptation wraps neighbor boxes at the cut and applies multilevel curvature
tagging, hysteresis, complete-family coarsening, wrapped buffers and
seam-aware balance before one fresh field reconstruction. Regrid keeps all
particle values and identities and the source inventory; the signed change
`U_new - U_old` enters mesh work, giving `H - H0 = physical_defect + mesh_work`.
An unchanged topology is a true no-op. Every fallible check precedes the first
public store, so a failed call leaves the previous state intact.

Raw checkpoints and archives without a harmonic field use tag
`:periodic_adaptive_composite_es`, schema 1, which also stores `background_density`
and the last `transport` record. Restore accepts changed particle counts and
topology under a matching fixed configuration and restores phi, phase, ledgers
and transport verbatim without solving. Cross-Julia bitwise portability is not
promised. For a mixed periodic/grounded mask, see
[mixed periodic and grounded axes](ADAPTIVE_COMPOSITE_ELECTROSTATIC.md#mixed-periodic-and-grounded-axes).

## Tests

`test/models/adaptive_composite_electrostatic.jl` and
`test/models/adaptive_composite_harmonic_profile.jl` cover the periodic
and harmonic paths. The second file compares the impulse and the path work of
a waveform with exact integrals and restarts it from both file formats.
