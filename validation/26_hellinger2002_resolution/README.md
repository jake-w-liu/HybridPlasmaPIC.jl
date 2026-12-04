# Hellinger et al. 2002 — Perpendicular-Shock Resolution Dependence

Reference: Hellinger, Trávníček & Matsumoto (2002), *Reformation of
perpendicular shocks: Hybrid simulations*, Geophys. Res. Lett. **29**(24), 2234,
doi:`10.1029/2002GL015915`.

## Reference result (Fig 1)

Fig. 1 plots the maximum magnetic gradient in the shock front, normalized by
`B₀`, against grid spacing `dx` for upstream β_p = 0.2, 0.5, 1.0 (β_e = 0.5,
M_A ≈ 6.6):

- **β_p = 1.0 (hot):** the gradient is resolution-independent at about 5.
  Proton reflection limits steepening and the shock is quasi-stationary.
- **β_p = 0.2 (cold):** the gradient rises as `dx` decreases (about 5, 13, 25
  for dx = 0.16, 0.08, 0.04). The front is nonstationary and grid-determined;
  the paper's conclusion is that 1-D hybrid codes cannot describe this case.

## What is tested

The case checks the trend, not the exact magnitudes. Each run drives a
sustained perpendicular shock with `PerpShock`, `ShockInjector` and
`step_shock!` (Lx = 80, upstream drift 4, β_e = 0.5, η = 0.02, 150 particles per
cell) at dx = 0.16 and 0.32. The step is `min(0.02, recommended_dt(...; safety = 0.8))`
with a fixed final time of 18. From t = 8 the front gradient `max|ΔB_z|/dx` is
sampled every 25 steps while the front stays more than 8 from either boundary,
and the samples are averaged.

Gated metrics (`26_hellinger2002_resolution.csv`):

| Metric | Pass condition |
|---|---|
| β_p = 1.0 resolution independence | relative change between dx = 0.32 and 0.16 at most 0.5 |
| β_p = 0.2 rises with refinement | fine gradient > 1.3 × coarse gradient |
| Cold steepens more than hot | cold fine/coarse ratio > hot fine/coarse ratio |
| β_p = 1.0 magnitude | within 30% of Hellinger's ≈5 at dx = 0.16 |

The β_p = 0.2 absolute magnitude (Hellinger ≈13 at dx = 0.16) is not gated,
because the cold front is nonstationary. The runner writes it to
`26_hellinger2002_resolution_informational.csv` and reports it as a `skip`.

## Running

The case is `default=false`.

```bash
julia --project=validation validation/run_validation.jl --case 26_hellinger2002_resolution
```
