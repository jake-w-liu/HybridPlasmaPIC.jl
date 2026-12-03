# Checked P2 paired-mode run

The primary calculation generated all sixteen poles in Julia from the physical model, not from the reference mode arrays. On both discretizations the plus-parity EM mode grew faster with the bare exterior or instantaneous mirror. With only the X return delayed, the minus-parity mode grew faster. The open electrostatic control favored minus on both grids. These are comparisons of two tracked branches.

## Poles and ranking

`λ=γ+iω`. Gaps are `γ_plus−γ_minus` (not the opposite sign). Numerical columns below are rounded; each `mode.toml` retains the full-precision complex frequency and iteration history.

| Grid | Model / return | Minus γ | Minus ω | Plus γ | Plus ω | Gap |
|---|---|---:|---:|---:|---:|---:|
| coarse | ES open | 0.0261174577 | 0.8935346664 | 0.0250978615 | 0.8701990967 | -0.00101959626 |
| coarse | EM open | 0.0255239185 | 0.8941541646 | 0.0260308383 | 0.8721203130 | +0.000506919741 |
| coarse | EM, τ=0 | 0.0260775628 | 0.8944407040 | 0.0264439497 | 0.8717789456 | +0.000366386904 |
| coarse | EM, τ=1.78 | 0.0257592078 | 0.8937797551 | 0.0255716419 | 0.8718105461 | -0.000187565924 |
| fine | ES open | 0.0258766111 | 0.8922425377 | 0.0251667017 | 0.8686416863 | -0.000709909394 |
| fine | EM open | 0.0251446917 | 0.8926183388 | 0.0256435040 | 0.8704380349 | +0.000498812262 |
| fine | EM, τ=0 | 0.0256976554 | 0.8930131985 | 0.0261022117 | 0.8701808367 | +0.000404556276 |
| fine | EM, τ=1.78 | 0.0254509251 | 0.8922551795 | 0.0252525065 | 0.8700408388 | -0.000198418562 |

## Numerical checks and limitations

- Against the fixed per-cell checkpoints, the maximum `|δλ|` was 2.08e-11; largest norm of the full, unprojected current residual was 1.61e-10. After one current-based complex gauge, max relative differences over all 16 states were current 5.55e-10, field 6.49e-10, incoming 2.12e-09, outgoing 2.87e-09.
- On both faces across four real frequencies the maximum joint Gram change was 5.84e-16, while the smallest Frobenius-norm change of the joint complex return map was 1.234. The largest independent DG/particle trace parity defect was 3.83e-11. Particle power was recomputed from both incoming and outgoing arrays, not inferred from the photon balance.
- The direct Bₓ-inclusive continuous Maxwell budget had maximum relative residual 1.69e-15. The *separately measured* projected kinetic work residual was 5.03e-08 at worst; this finite DG projection defect was not set to zero.
- Across the physical union of the coarse/fine meshes the six-field L² overlaps ranged 0.988072–0.990719. The largest relative six-field change after the common current phase was 0.154. Stable ranking does not mean the profiles coincide.
- At both fine delayed final poles, a newly assembled full dense orbit-moment matrix, cold solve and joint traces reproduced the live residual vectors to 6.33e-16. The maximum absolute norm of these independent unprojected residuals was 5.15e-11.
- Independent mixed verification (Julia network and root, live pinned Python/SciPy/C++ physical blocks) reproduced all six coarse EM poles. Native versus mixed: max `|δλ|` 1.61e−11, max same-gauge relative difference 2.21e−9 over the currents, fields, particle traces and four source-population arrays. The mixed results are not reported as native calculation.

## Why the ranking changed

A counterfactual keeps each mode’s nonradiative rates fixed at τ=0 and changes only the measured outward photon rate. It predicts the **wrong sign**. Below, contributions are changes of *plus-minus* rates, τ=1.78 minus τ=0, with each mode normalized by its own continuous `2U`. Negative trapped-energetic contributions dominate the net change.

| Grid | Fixed-work final gap | Actual final gap | Photon contribution | Trapped energetic | Trapped ambient | Passing particles | Cold | Rate-change closure error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| coarse | +0.000255406921 | -0.000187565924 | -0.000110979984 | -0.00159392921 | -3.7815543e-06 | +0.000117023063 | +0.00103771485 | -9.33029164e-12 |
| fine | +0.000289079092 | -0.000198418562 | -0.000115477184 | -0.00175521253 | -3.43053479e-06 | +0.000126601501 | +0.00114454391 | +4.05554897e-12 |

An independent fine minus `r_X=+0.3`, τ=0 control continued from the freshly solved open mode gave `δγ=-0.000114639033`; changing only its measured photon loss predicted `+9.13607143e-05`. The complex field/current/traces and work rates were checked against the separate pinned positive-mirror audit.

## What was, and was not, regenerated

- A native bounded-contour pilot independently assembled the boundary, plus and minus determinants of EM, ES, instantaneous and delayed models at `0.024+0.8i`. The separate dense sweep had at least 32 fresh points at this run snapshot; 192 physical determinants at 16 shared coordinates were directly compared (max phase/log-magnitude errors 4.12e-12/6.61e-12). This is **not** a certified fresh whole-contour count; only a completed, phase-resolved nested sweep can make that claim.
- Conditional only: unwinding the archived 267-node EM and 209-node ES determinant contours returned (minus,plus) = (2,1) and (2,2). The 77-node controlled/physical ratio contour gave zero change in both sectors at both delays. These counts apply to `0.024≤γ≤0.075`, `0.8≤ω≤1.05`, not the whole unstable spectrum.
- Conditional only: blind rank-40 DMD on archived complete six-field pulses, then midpoint mapping and projection to the coarse field space, gave overlaps 0.9999999995, 0.9999999908 (minus, plus) against freshly generated open poles. Zero-energetic-population final electric / initial magnetic norms were 0.00490875, 0.00384175. No fresh time-domain evolution or all-frequency stability conclusion is claimed.

## Reproduction and evidence

Commands and input restrictions are in [README.md](README.md). The production flags were `OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 JULIA_PKG_OFFLINE=true` with `julia --startup-file=no --compiled-modules=existing --project=.` (Julia 1.13.1, arm64 macOS). In the isolated pre-integration checkout, the native driver loaded committed `TPSOpenKinetics` blobs staged outside the worktree: `7d4e8ef` for the initial EM tangent sweep and `cfae6c6` for the independently assembled dense tangent. The integrated invocation has no staging step. No archive-solved arrays entered either primary tangent.

Generated data are not in Git. Per cell: `native/{grid}_{parity}_{kind}/{open,mirror,delayed}/` (ES: `open/`); additional positive control: `native/fine_positive_control/positive/`. Raw pole comparisons: `checked-native-all.json`; profile refinements: `checked-native-refinement.json`; independent packed-orbit certificate: `native-final-dense.toml`; direct budgets: `native-{coarse,fine}-budget.toml`, `verified-native-{coarse,fine}-pair-budget.json`, `verified-positive-control.json`; real sample comparisons: `checked-partial-census.json`; archived conditional inputs/outputs: `conditional-inputs/input_sha256.json`, `conditional-native.toml`.

Checks: 94 mode assertions and 260 existing TPS assertions; 7 additional census assertions including rejection of nonzero eliminated-boundary winding; five intentional corruptions of real mode data (missing, oversized or nonfinite field, outgoing trace sign in the wrong common gauge, and correlated particle ledger corruption). A complete package test suite was not part of this scoped run.

### Independent census-checker follow-up (not a physical endpoint)

At the 80-node handoff snapshot, all 80 native node files matched a separately
observed SHA-256 inventory. At 39 shared physical coordinates, the maximum
phase/log-magnitude deviations from the pinned controls were 1.43e−11 and
6.61e−12. The first 60-node mesh returned **three** plus-sector turns in both
EM and ES: not the resolved reference counts of one and two. Its maximum
absolute phase increment was 3.013 rad (gate π/3). No native `complete.toml`
existed. The default physical checker **refused**, did not publish output, and
the explicit diagnostic returned `complete:false`, exit 3. The raw receipts
are `census-independent-handoff-prefix.json`, `census-independent-handoff-gate.err`
and `census-cross-poles.json` in the evidence directory.

An analytic Julia/Python cross-language test exposed a second distinct reason
to refuse a raw completion flag: all absolute windings resolved on a 240-node
mesh while the controlled/open ratio did not. The bounded continuation needed
30 new disjoint physical-coordinate evaluations of the **analytic test function**;
the independently reconstructed ratio windings included both −1 and +1. That
synthetic endpoint also failed an attempted physical-archive certification, as
required. Only a **new**, successful `verify_full_census.py` output from the
real native calculations can supersede the physical prefix status above.
