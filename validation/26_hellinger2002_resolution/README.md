# Hellinger et al. 2002 — Perpendicular-Shock Resolution Dependence

Validates against **Hellinger, Trávníček & Matsumoto (2002)**, *Reformation of
perpendicular shocks: Hybrid simulations*, Geophys. Res. Lett. **29**(24), 2234,
doi:`10.1029/2002GL015915` (paper in `ref/`).

## Reference result (Fig 1)

The maximum magnetic gradient `max|dB_y/dx|/B₀` in the shock front vs grid spacing
`dx`, for upstream β_p = 0.2, 0.5, 1.0 (β_e = 0.5, M_A ≈ 6.6):

- **β_p = 1.0 (hot):** gradient is **resolution-independent** (≈ const ~5) — proton
  reflection stops the steepening; the shock is quasi-stationary.
- **β_p = 0.2 (cold):** gradient **rises** as `dx` decreases (≈ 5 → 13 → 25 for
  dx = 0.16 → 0.08 → 0.04) — grid-determined, nonstationary. Hellinger's headline is
  that 1-D hybrid codes **cannot** describe the nonstationary (cold) case.

## What is tested

The physically meaningful **trend** (not the exact magnitudes): with sustained
injection, the model's front max-gradient is approximately resolution-independent for
β_p = 1.0 and rises with refinement for β_p = 0.2, and the cold case steepens more
strongly than the hot case. Only the resolvable `dx = 0.16, 0.32` are used, and
each run now uses `recommended_dt` with safety 0.8 while keeping the same final
time. The former fixed `dt = 0.02` was already 1.74× the recommended step at
`dx = 0.16`, which produced a grid-scale blow-up (see §10.3).

## Result (honest)

**Gated (pass):** β_p=1.0 resolution-independence (relative change < 0.5); β_p=0.2
gradient rises with refinement; cold steepens more than hot; β_p=1.0 magnitude
≈4.72 vs Hellinger ≈5 (relative error 0.057).

**Skip (informational):** the β_p=0.2 absolute gradient is still not a gated
observable because the cold front is nonstationary. With the documented stable
step (`recommended_dt` = 0.0115 at `dx=0.16`) the current run measures **7.939**
vs Hellinger ≈13, i.e. 0.61×, which is the expected order of magnitude. The older
fixed `dt=0.02` was 1.74× the recommended step and produced the `1.879e40`
grid-scale blow-up; that value was a CFL artifact, not the cold-shock trend. The
runner writes `26_hellinger2002_resolution_informational.csv` and emits a `skip`
result for this magnitude; the trend gates above remain mandatory.
