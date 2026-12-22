# SVC Fig. 6 — smooth electrostatic reflecting layer

`TPSSurfaceLayer` computes the finite-width surface eigenmode in Julia. This is a
linear kinetic response in a prescribed confining potential, **not** a self-consistent
open sheath, electromagnetic calculation, or particle simulation. Density and particle
flux alone cannot determine damping. The generator solves the perturbed Poisson equation
for a complex field at every width, sign and distribution control. No Python solver,
reference files, archived initial roots or fitted response curves enter generation.

## Run (from package root)

```sh
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 JULIA_PKG_OFFLINE=true
julia --startup-file=no --compiled-modules=existing --project=. test/verification/tps_surface_layer.jl
julia --startup-file=no --compiled-modules=existing --project=. benchmark/tps_papers/layer/generate.jl "$OUT"
# PY: Python ≥3.11 with NumPy and SciPy; PAPER: immutable surface_velocity_correlations root
PYTHONDONTWRITEBYTECODE=1 "$PY" benchmark/tps_papers/layer/verify.py "$OUT" "$PAPER" > "$REPORT"
PYTHONDONTWRITEBYTECODE=1 "$PY" benchmark/tps_papers/layer/tps_verify_failures.py "$OUT" "$PAPER"
```

`OUT` must be **new**, with an existing parent; keep `REPORT` outside it. Incomplete runs
remain inspectable and lack the final `generated.sha256`; neither normal generation nor
verification can silently reuse a partial result. Use one process at a time. There is a
preallocation limit of 2.5 GB (decimal) for **all** retained orbit tables, separate from
Julia, BLAS and small dense solve workspaces. The largest production table set is
2,251,080,000 bytes. Tables are released between widths and never exported.

The [surface figure renderer](../surfacewave/README.md#render-the-six-figures-from-native-results) plots the three Fig. 6 panels from `profile.csv` and `fig6.csv` alongside the five specular figures. It does not use archive plots.

## Equations and provenance

Distances are in v₀/ωₚ, velocities in v₀, frequencies in ωₚ. For ℓ>0 the electron
potential energy is `V=exp(-x/ℓ)`. Each normal Gaussian of variance T has density
`w exp(-V/T)`; the tangential variance is `s²=1−U²`. The `p=2`, `U=.65`, `d=.9`
mixture has `(weight,T,drift)` = `(1/4,1−d,+U), (1/2,1,−U), (1/4,1+d,+U)`.
The factorized control gives each normal temperature both drifts with half its weight.
The local **particle** flux is Σ nⱼuⱼ; electron electric current has the opposite sign.
The sheet particle flux is ℓ Σ wⱼuⱼ log Tⱼ. The external supporting charges are fixed.

The sign convention is **exp[i(ωt−ky)]**, so positive Im ω is damping. Along the exact
backward normal orbit we integrate the causal kernel

```
exp[−i(ω−ku)t − k²s²t²/2] × [−i(ω−ku)/T + k²t(1−s²/T)].
```

The response includes the separate instantaneous `nⱼ φ/T` term. The smooth orbit
conserves `vₓ²/2+V`; a log-energy/rapidity representation crosses the turning point
even when the initial `exp(-x/ℓ)` underflows. ℓ=0 instead uses `|x−vₓt|` on x≥0.
Clamped cubic B-splines collocated at Greville points give one Poisson equation per
coefficient. Trajectories outside the grid see an exponentially continued field, matching
the two vacuum Robin conditions. Real normal-velocity averages of the four active
splines are reused across frequencies, signs and controls. A complex secant solve from
`1/√2+|k|` (cold frequency plus a thermal frequency scale) replaces one row by `φ(ℓ)=1`;
the dropped row supplies the scalar root equation. The solver checks the frequency
update, dropped row, scaled backward error **and** the original units of every equation.
A small scaled error alone is insufficient for very fine wall knots.

The model, widths and explicit quadrature/mesh design come from the immutable SVC
archive: `paper/paper.tex` (smooth reflector and Fig. 6), `code/make_figures.py`, and
`code/smooth_boundary/{characteristic_solver,width_scan,summarize_results}.py`. The
SHA-256 of its `MANIFEST.sha256` is
`1ebf676b8900d690d051d4d301cd15fae3522e713eb529d2480278860596fdd2`.
All knots, abscissae, orbit integrals, spline coefficients and eigenvalues here are
computed afresh. No archive Python module is imported, including in the checker.

| Campaign | Widths ℓ | h; points per ℓ | Time panels scale; GL order | GL order per positive v panel | Cases per width |
|---|---|---|---|---|---|
| coarse | 0,.1,.2,.3,.5,.7,1 | .10; 8 | 1; 4 | 12 | correlated ±, control ± |
| refined | same | .06; 10 | .75; 4 | 20 | same |
| narrow | .01,.03 | .06; 10 | .75; 4 | 20 | correlated ± |
| quadrature only | .3 | .06; 10 | .5; 4 | 32 | correlated ± |
| extended domain/cutoffs | .3 | .06; 10 | .75; 4 | 20 | correlated ± |

All use `|k|=.1`. The default domain runs from `−ℓ log(45)` to `7/|k|`, time to
`9/(|k|s)`, and |vₓ| to `8.5√T`. The extended check appends intervals (60, 10, 11,
10, respectively) without moving interior spatial/temporal panels. The near spatial
mesh overlaps a barrier mesh through 10ℓ; the far mesh is graded by 1.08. Positive
velocity panel edges are `0,.2,.5,1,2,3.5,5.5,8.5` in units of √T, reflected for negative
velocities. Time panels through 8, 32 and the cutoff have maximum widths .35, .8, 1.5
times the campaign scale. Refinement changes both quadrature and space unless labeled
otherwise; the domain check changes spatial, time and velocity cutoffs together.

## Output and independent checks

- `profile.csv`: 2,801 equilibrium points. Panel (a) is the subset from x/ℓ=−3 to 7
  at spacing .02 (zero-based data indices `200:2201:4` in Python).
- `poles.csv`: 64 signed characteristic poles with mesh dimensions, physical/numerical
  inputs, residuals and signed sheet flux. Each case has `knots.csv` (shared per width)
  and a mode CSV with collocation x, V, density, current, complex φ, Eₓ, Eᵧ and spline
  coefficients. Field units are normalized: `Eₓ=−φ′`, `Eᵧ=ikφ`.
- `integral_wall.csv`: four independent hard-wall poles via `TPSSurface.surface_pole`,
  including doubled-q/time checks. **Only this integral** supplies the ℓ=0 plotted point.
  The two ℓ=0 characteristic meshes are separate convergence tests.
- `fig6.csv`: panels (b,c), both directional damping rates, signed control solutions and
  ratios. The plotting rule uses the refined curve and the six finite-width coarse ratios.
- `verify.py` checks generated file hashes/coverage, archive hashes, all 64 signed poles,
  four integral poles, every profile and mode sample, all 36 available archived field
  sets, mesh parameters, gauge, both boundary equations, and refinements. The smooth
  archive uses exp[i(ky−ωt)]; both **ω and the field/coefficient arrays** are conjugated
  for comparison. No coarse field NPZ exists: coarse poles have archive comparators;
  coarse fields are checked by spline reconstruction, direct equations and refinement.
- `check_modes.py` evaluates independent SciPy splines and recomputes **unscaled**
  causal Poisson rows at the normalization point (nearest interior Greville row), x≈4
  and the penultimate point for every eigenmode. It integrates the solved field directly,
  not the stored Julia operator. It never solves for ω or produces panel data. Archive
  poles must match within 5×10⁻⁷ ωₚ; normalized fields/coefficients within 2×10⁻⁵;
  the independent sampled Poisson residual must be ≤3×10⁻⁶. Finite-width convergence
  thresholds are 0.265% in damping (0.26% rounded in the paper), 10⁻³ in sampled φ.
- `tps_verify_failures.py` alters disposable copies to test missing/bad inputs and
  physical failures; it does not edit either source of evidence. JSON reports retain
  numerical deviations and exit nonzero for a failed gate.

## Measured production results

| ℓ | Γ₊ | Γ₋ | Γ control (+k) | Γ₊/Γ₋ |
|---:|---:|---:|---:|---:|
|0 (integral)|.02511586154|.01782759200|.02128044225|1.408819629|
|.1|.02158791662|.01524940188|.01827366760|1.415656613|
|.2|.01874117299|.01304111372|.01576878178|1.437083779|
|.3|.01659266898|.01128367006|.01382374628|1.470502849|
|.5|.01395866158|.00892516049|.01131575876|1.563967571|
|.7|.01283358296|.00763093589|.01006584410|1.681783615|
|1|.01275071791|.00681838054|.00951331550|1.870050788|

The largest finite-width coarse-to-refined relative damping shift was **0.251835%**
(ℓ=.1); a close archive match is **not** continuum accuracy. At ℓ=.3, the isolated
quadrature shift was at most 8.18×10⁻⁹ ωₚ; the extended-cutoff shift was 2.15×10⁻⁷ ωₚ.
The refined ℓ=0 spatial solve still misses the independent integral by **1.254×10⁻⁴**
(+k), **1.107×10⁻⁴** (−k). The .01/.03 linear narrow-width extrapolation misses by
9.928×10⁻⁵ and 9.717×10⁻⁵, respectively. These are not zero error bars. The
correlated flux spans −0.09808681046 to +0.01746373303, with integrated flux per ℓ
−0.2698688211. The factorized control has zero flux and reciprocal poles.

The checked single-thread Julia 1.13.1 run took 845.72 s wall/160.03 s user on a
shared host (2,996,322,304 bytes maximum RSS; macOS peak footprint 4,441,329,672
bytes). The worst archive differences were 1.77×10⁻¹⁰ in ω and 9.47×10⁻¹¹ in φ.
The largest native unscaled equation defect was 4.11×10⁻⁸; the independent direct
check found 4.19×10⁻⁸. The scaled relative residual alone was at most 1.23×10⁻¹⁴.
The largest sampled finite-width change in normalized φ on refinement was 9.06×10⁻⁵.
As a non-paper stress control, at ℓ=10⁻⁵, h=.4, three wall points per ℓ, time scale 2,
velocity order 6, a returned scaled border residual of 1.78×10⁻¹⁶ previously hid a
3.29×10⁻⁵ unscaled dropped-row defect; the physical-unit gate rejects that solve.
This is a discretization/conditioning limitation, not a newly resolved narrow-layer pole.
