# Fresh prepared-state wave bridge (P3, seed 744)

This is a distinct experiment from the eight supplied-state arms in `../nonlinear/`. It takes **only** the paired v2 preparation receipts, their bound marginal at `τ=160.1125`, and the physical driver metadata/grid prescription as wave inputs. It produces a positive neutral perturbation and evolves each branch with the shared `TPSNonlinear` Radau solver. It never reads archived seed arrays, fitted poles, later particle observations, the mechanical-force table, or a saved wave trajectory to initialize or advance a wave. Only the **post-run** conditional comparison reads the independently measured later 3V force knots. Final profiles are not fitted to the other experiment.

## Prescribed seed

The recipe is `kinetic_transition/paper/sections/wave_model.tex` (paired seed/normalization), `exploration_next/quasilinear/{time_dependent_recorded.py,common_positive_seed.py}` (neutral moment and admissible shape), and `fast744_fixed_endpoint_manifest.json` (grid/field amplitude). `geometry.py` calls the existing prescribed `primary.geometry` discretization on the **pinned physical JSON only**. Julia recomputes the physical 64-energy-node response marginal, its weighted cubic derivative and the active 3-point quadrature nodes; no archived list of beam velocities or beam modes is read. `nonlinear/load.jl` supplies the same `TPSOnset.frozen_state`, profile sampler, mirror, time-dependent source and projected diffusion to the producer and wave solver. No Python wave solver is used.

- For `m=1:4`, `k=.04m`, `E=5e-9 exp(+.7 i(m−1))` in the code's `exp(+imφ)` convention (conjugate for the paper). Higher modes 5–8 start at zero. `φ₀=.0385` is the prescribed acoustic phase speed, not a measured eigenvalue. Evaluate `Iₑ = nₑ Re[∫F′ₑ/(v−φ₀−i·10⁻⁷) dv]` on the **fresh retained** smoothed electron histogram. This is a fixed-phase electron response, not a dispersion-root selection. The weighted passive-beam coefficients are `g_b = E H′_b Δv / [2e-5 + i k(v−φ₀)]`; `2e-5` is the declared neutral-seed regularizer in plasma units, not a target growth rate. Write `ρ_b=−Σg_b`, `j_b=−Σv_b g_b`.
- Target density/longitudinal flux moments: `dnₑ=−i E Iₑ/k`, `dpₑ=φ₀ dnₑ`, `dnᵢ=i k E+dnₑ−ρ_b`, `dpᵢ=φ₀ dnᵢ−(j_b−φ₀ρ_b)`. Thus `ρ=i k E` and `J_lab=φ₀ρ` (zero initial moving-frame current). This propagating, spatial-average-neutral perturbation does **not** impose zero local charge on a nonzero electrostatic Fourier field.
- For each species on the physical velocity grid, use `L=F_H F_R/(F_H+F_R)` (zero where both vanish), `M=∫L`, `u=∫vL/M`, `V=∫(v−u)²L/M`. The common ambient coefficient is `L/M × [dn+(dp−u dn)(v−u)/V]`. Require the actual number and flux moment, Gauss and moving-current residuals and `F_branch−2Σ|g_m|≥0` on both branches. No clipping. The matched-envelope builder uses the first native grid spacing, as in the reference recipe; the independent check uses the solver's end-to-end grid spacing. Floating-point residuals need not match byte for byte. Beam perturbations are linear response coefficients, not a nonlinear beam-positivity claim.
- This uses the published *prescription*, not its coefficients: the two initial 3V preparations and distributions are a different particle realization. The history and reset **in this pair** get identical perturbations but distinct mean profiles, temperatures/covariances, projected diffusion and wave-free trajectories. There is no assumption of a growing or resolved result.

The standard production settings are unchanged: 16,385 velocity nodes per species (`±12`, `±0.15`), eight positive harmonics, maximum plasma step 400, advection fraction 0.8, actual `ν*/ωpe`, kinetic passive beam, symmetric electron inflow. Advance from `160.1125` through the exact source corner `160.15` to `160.155`. The simultaneously solved wave-free electron and proton distributions are `species{1,2}_ref.bin`. They are not late particle snapshots and do not use the conditional field as a source.

## Run and verify

Use new private paths **outside** the archive, checkout and input evidence. All SHA arguments are hashes of **exact file bytes** from the producing stage or separately reviewed inventory (not hashes computed from an untrusted replacement). `P3` denotes `priority3_complete`. The fresh preparation root is organized `BOUND/seed744/{history,reset}` and `BOUND/forces/seed744/{history,reset}`. Pin both preparation `complete.toml` digests before building the pair; record each output receipt digest when it is produced, not by selecting a directory by name later.

```bash
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 JULIA_PKG_OFFLINE=true OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHON=/path/to/verified/venv/bin/python
J=(julia --startup-file=no --compiled-modules=existing --project=.)
set -eu
B=benchmark/tps_papers/prepared_wave
# P3, BOUND, OUT are paths. HCOMP, RCOMP, HFORCE, RFORCE are four externally
# trusted preparation/force complete.toml SHA-256s (not the force.toml SHAs).
# Hash only our own outputs immediately on creation in this private new dir.
sha() { "$PYTHON" -B -c 'import hashlib,pathlib,sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())' "$1"; }
mkdir "$OUT"
"${J[@]}" "$B/seed.jl" "$P3" "$BOUND" "$HCOMP" "$RCOMP" "$OUT/pair"
PAIR_SHA=$(sha "$OUT/pair/pair.toml") # also printed by seed.jl
"$PYTHON" -B "$B/verify_seed.py" "$P3" "$BOUND" "$OUT/pair" "$PAIR_SHA" "$HCOMP" "$RCOMP"
for m in history reset; do
  if [ "$m" = history ]; then FORCE_SHA=$HFORCE; else FORCE_SHA=$RFORCE; fi
  "${J[@]}" "$B/run.jl" "$OUT/pair" "$PAIR_SHA" "$m" "$OUT/$m"
  WAVE_SHA=$(sha "$OUT/$m/complete.toml") # absent for a step-limited prefix
  "${J[@]}" "$B/finish.jl" "$BOUND" "$OUT/pair" "$PAIR_SHA" "$m" "$OUT/$m" "$WAVE_SHA" "$FORCE_SHA" "$OUT/products-$m"
  PRODUCT_SHA=$(sha "$OUT/products-$m/complete.toml") # also printed by finish.jl
  "$PYTHON" -B "$B/verify_wave.py" "$P3" "$BOUND" "$OUT/pair" "$PAIR_SHA" "$m" "$OUT/$m" "$WAVE_SHA" "$FORCE_SHA" "$OUT/products-$m" "$PRODUCT_SHA"
done
```

`run.jl` additionally accepts `[TOTAL_STEP_LIMIT] [RESUME]` via the canonical guarded checkpoint path. A bounded prefix lacks a `complete.toml` and cannot be reported as an endpoint. A resume uses the original trusted local Julia Serialization checkpoint, same code and same seed digest. `pair.toml` binds **both** exact run/histogram/branch completion identities and the individual `inputs.toml` files; those bind every grid and modal byte array. `complete.toml` in each wave directory binds `run.toml`, `status.toml`, `history.tsv` and the complete portable endpoint (including both reference distributions), not the executable checkpoint. Mode, seed, common original cutoff, driver, and seed time are independently checked. Supply the reviewed roots; SHA checks prevent accidental substitution, not malicious replacement of every trust anchor.

`finish.jl` consumes only a matching complete wave, force receipt and v2 stage. It converts **all four** certified force knots to `time,h,E_collision[time,h],E_escape[time,h],E_bath[time]` without changing signs; checks the original counts/3V checkpoint digests; preserves the sampling errors and source hashes; and calls the same product-of-interpolants integrator as `nonlinear/conditional_work.jl`. The current is the actual causal nonlinear current, not the preparation driver's tabulation or the current from another branch's final wave. The numerator is the measured signed stage integral `extra`, checked against `work−refwork`. The mechanical field uses `m_e v₀ ν*/e`; work is in `n_ref m_e v₀²`. All three `h` are reported. Only for a resolved numerator (`|extra|>100×max(1e-12,peak energy defect,subtraction defect)`) report ratios at `h=.0025`: against non-inertial work, and against `refwork+noninertial`. Otherwise carry the signed measurement and its floor, with **no ratio** or inferred sign. The field comparison uses the last stage-averaged additional field versus the interpolated endpoint mechanical field; it is not a claim of instantaneous timestep convergence.

`verify_seed.py` independently reconstructs the bound histograms, Faddeeva susceptibility, physical weighted beam derivative, seed moments, common envelope and nonnegative bounds. `verify_wave.py` verifies source/current history, projected diffusion, raw endpoint Gauss/energy/current on *both* native and wave-free arrays, a separate wave-free characteristic solution, conjugate manuscript phase-space reconstruction, slope slices/rates, temporal work arrays, trial-specific force identity and three independent Gaussian-quadrature work integrals. Only physical archive equations/driver metadata are used in these checks; no archived wave results are inputs. See `CHECKED.md` for actual scientific measurements and limitations.
