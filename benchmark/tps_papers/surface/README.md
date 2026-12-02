# Specular surface damping

From the package root:

```sh
julia --project=. benchmark/tps_papers/surface/generate.jl "$OUT"
python3 benchmark/tps_papers/surface/verify.py "$OUT" "$PAPER_ROOT/surface_velocity_correlations"
```

Use a new directory for `OUT` with an existing parent. The first command uses no archived data. It solves for the positive-frequency poles of the nonretarded specular plasma–vacuum interface from the cold starting frequency `1/√2`. The dielectric uses a rotated causal time integral over the specified Gaussian populations; the normal-wavenumber integral uses the inverse longitudinal dielectric. The sign convention is `exp[i(ωt − ky)]`: positive `imag(ω)` is damping, not growth. It is not a time-domain PIC plasma boundary or a retarded Maxwell simulation.

`poles.csv` contains the six signed primary poles for correlated, reversed and matched factorized states at `|k|=0.1`, plus both directions for 60 points on the correlated curve. Each row reports two independent quadrature resolutions and both residuals. `contrast.csv` contains the associated signed contrasts. Relative excess means `100 × (Γ+ − Γ−)/Γ−`; reversing the correlation inverts the ratio, not the percentage. The separate reader verifies every row against the hash-pinned `results/main_results.json`.
