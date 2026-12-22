# Case 33 — Raycon paper validation

This case compares the `Raycon` ray-tracing and mode-conversion module with three
papers. Local copies are in the workspace's sibling `ref/` directory:

- `jaun2006.pdf`: Jaun et al., "Eikonal waves, caustics, and mode conversion in
  tokamak plasmas", PPCF 49 (2007), Figs. 3-10.
- `tracy2001.pdf`: Tracy et al., "A ray-based algorithm for multi-dimensional
  linear conversion", Phys. Lett. A 290 (2001), Eqs. (20)-(22).
- `tracy2007.pdf`: Tracy, Kaufman and Jaun, "Local fields for asymptotic
  matching in multidimensional mode conversion", Phys. Plasmas 14 (2007),
  Eqs. (54)-(58).

## What is tested

The exact theory identities have tight tolerances:

- Tracy: `tau = exp(-pi*eta2)` (to 1e-12), unitarity `tau^2 + abs2(beta) = 1`
  (to 1e-10), and the transmitted ray on the dispersion surface `U = 0` (to 1e-8).

The paper comparisons have loose tolerances. Their targets come from the paper
text and from reading values off the figures:

- Jaun Figs. 3-4, D(20%He3) mid-plane: projected launch, at least two
  conversions, first incoming and transmitted phase-space points, both
  transmission coefficients, the coupling `eta2`, and the symmetry of the two
  mid-plane transmissions.
- Jaun Figs. 6-7, off-mid-plane: the fixed launch
  `(R, Z, kR, kZ) = (3.45, -0.31, -27, 0)`, at least two conversions, the first
  incoming `kZ`, and both transmission coefficients.
- Jaun Figs. 9-10, D(20%H) strong coupling: He3 replaced by H with `B0 = 3.0 T`.
  Checks the launch point, at least four conversions, the first two `eta2`
  values, the minimum `eta2` of the first four conversions, and negligible
  transmission (`tau ≤ 1e-7`).

A missing conversion event or an out-of-tolerance comparison fails the case.

## Setup choices

- Figs. 3-4 use the upstream `jet06` preset (`iaspr=0.3`, `ne=7.0e19 m^-3`,
  `nD=5.6e19 m^-3`, `nHe3=1.4e19 m^-3`), which reproduces the plotted launch and
  mid-plane trajectory. The later quasi-neutral edit `ne = nD + 2*nHe3` moves the
  same launch to a different point on the dispersion surface, so it is not used.
- Figs. 9-10 use the upstream `ray05` H-profile choice `naH = 0.5`. With
  `naH = 1.0` the same launch gives a weak second event instead of the paper's
  negligible transmission.

## Running and artifacts

The case is not in the quick set:

```bash
julia --project=validation validation/run_validation.jl --case 33_raycon_paper_validation
```

All files are written to `artifacts/` with the prefix `33_raycon_paper_validation`:

- `.csv`: the gated metrics;
- `_conversions.csv`, `_fig6_7_conversions.csv`, `_fig9_10_dh_conversions.csv`:
  per-conversion phase-space, coupling and validity diagnostics;
- `_phase_space.csv`/`.pdf`: computed and paper `(R, kR)` points (Fig. 3 overlay);
- `_fig6_7_rz.csv`/`.pdf`, `_fig9_10_dh_rz.csv`/`.pdf`: computed `(R, Z)` traces
  with the launch targets.

`plot.jl` makes the PDFs. Unit tests for the module are in `test/raycon/raycon.jl`.
