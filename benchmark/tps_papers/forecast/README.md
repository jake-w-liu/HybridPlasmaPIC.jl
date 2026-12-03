# Forecast the positive-phase ion-acoustic onset

For new native particle runs, see [Forecast from fresh retained histories](FRESH.md). The commands below reproduce the **conditional archived experiment** (33 of 36 in-bracket predictions; three misses), not an independent stochastic preparation.

This benchmark has two inputs with different roles. `generate.jl` predicts the crossing from the three initial electron/proton observations at τ = 160.1125 and the prescribed mirror driver. `observed.jl` estimates margins from all six observation times per preparation. The forecast never reads those later observations, archived crossing times, or the reference landscape.

From the package root, with Julia and Python 3.11+ with NumPy installed:

```sh
STUDY="$PAPERS/priority3_complete/kinetic_transition"
INPUTS="$STUDY/compact_inputs"
mkdir -p "$RUN/initial/onset"
cp "$INPUTS/driver.json" "$RUN/initial/"
for seed in 744 746 747; do
    cp "$INPUTS/onset/s${seed}_tau_0160.11250.npz" "$RUN/initial/onset/"
done
julia --project=. benchmark/tps_papers/forecast/generate.jl "$RUN/initial" "$RUN/predictions"
julia --project=. benchmark/tps_papers/forecast/observed.jl "$INPUTS" "$RUN/measurements"
python3 benchmark/tps_papers/forecast/verify.py "$STUDY" "$RUN/predictions" "$RUN/measurements"
```

Use a new `RUN` outside the paper archive. Set `PYTHON` if Julia should use a different interpreter to decode the pinned NPZ files. The decoder reads primary measurements; Julia performs the mixture reconstruction, causal beam and inflow integrals, core-minimum search, and crossing solve.

- `forecast.csv` contains 36 predictions: three preparations, three electron widths and four ion reconstructions. `predicted_states.csv` gives the forward margins and slopes at fixed observation times. The three primary crossings are re-solved with doubled source, phase and quadrature resolution in `refinement.csv`.
- `shape.csv` and `boundary.csv` give the signed Penrose surface and shape thresholds. A blank margin means **no tracked minimum**, not a stable zero. The interpolation preserves density and first and second parallel moments; it is not a new particle preparation.
- `observed.csv` and `skewness.csv` use contemporaneous measurements. The third-order Gram–Charlier closure is signed, not a positive distribution. This diagnostic searches the positive ion-acoustic branch; it does not certify the full spectrum. The verifier compares its selected margins with the archived full search.

`verify.py` compares the complete grids and missing-value patterns, checks current increments and moment preservation, and scores every prediction against its own held-out bracket. A bracket is a change of sign in particle point estimates, not a confidence interval. These calculations freeze collisions and escape over the short forecast; they do not regenerate the particles or evolve a nonlinear wave.
