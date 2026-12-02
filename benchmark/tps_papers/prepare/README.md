# Fresh P3 collisional preparation

This is a local, spatially homogeneous, prescribed-current 3V electron/proton calculation. `TPSPrepare` starts with two independent Maxwellian samples, not archived particle coordinates, observer bins, or fitted poles. **All time steps, scattering, sources, reset, observers and response generation are Julia.** `driver.py` uses NumPy only to decode eight arrays from a hash-pinned physical driver and its normalization constants. `verify.py` is a separate Python/SciPy check of completed files. It is never called by the generator.

## Physical and numerical contract

Velocities are in units of the reference electron speed; time is in reference collision units (not inverse plasma frequencies). Each marker has weight `1/Nref`. The velocity temperature convention is `θ = (2m/3) trace(cov(v))`. Fresh electrons start at θ = 1, protons at θ = 0.5. Their sample means are subtracted and scalar temperatures restored. The ion count is fixed. At each event-aligned step:

1. Round the prescribed electron density times `Nref` to the nearest integer. Remove uniformly without replacement, or inject unshifted laboratory-frame thermal electrons at the **previous** central electron temperature.
2. Draw fresh disjoint ee and pp pairs, then pair every electron with a distinct proton. Rotate each relative velocity about a uniform azimuth in the pair center-of-mass frame. With relative speed `g` the diffusion strength is `4 n_e Δτ/g³`, `4 n_i Δτ/(m²g³)`, or `n_i Δτ (1+1/m)²/g³` respectively. For an odd self population only one random marker sits out and the active strength gets `N/(N−1)`. The native heat table is built anew from the spherical Legendre series (`〈P_l〉=exp(−l(l+1)s/2)`), at 384 log strengths × 2049 logit quantiles with 2049 polar-angle nodes. For `s<0.002` the small-angle Nanbu asymptote is used; above 20 use isotropic scattering. No C++ binary or stored inverse CDF is needed.
3. Apply the external fast beam's midpoint parallel acceleration and independent Gaussian increments with variance `2 D Δτ` in each velocity component. Protons get the prescribed ion drift and diffusion divided by `m²`. This additive bath is **not** a relativistic binary ambient collision operator.
4. Replace escaping electrons with probability `1−exp(−a|vz|)`, `a=Δτ/(3×150)`. The incoming normal law is proportional to **that same factor** times the current central Maxwellian (flux proposal and exact finite-step rejection). Tangential components are Maxwellian. It is not ordinary isotropic thermal reinjection.
5. Apply a longitudinal kick `−u` to electrons and `+u/m` to ions, with `u=(b+n_e〈v_ez〉−n_i〈v_iz〉)/(n_e+n_i/m)`. Densities here are the **realized** counts. Record realized density-source, residence, both bath and field work/momentum budgets; fail on conservation or current error.

The fresh streams are Julia `Xoshiro`, **not** NumPy's recorded PCG64 draws. The two branches restart from the **same** prepared cutoff checkpoint, including its RNG. At the interpolated falling zero of the supplied current only the reset branch redraws the electrons. Center, whiten and color the 3V normal sample to the measured full covariance and add the old 3V mean. Protons and the main stream are not touched. The separate reset seed is `1_000_000 + 1000 × preparation_seed + 160`. Subsequent escape counts/draw consumption can differ; there is no claim of matched particle-by-particle noise after intervention.

Every observed histogram counts *all* markers, retaining exact mean, population covariance, parallel skewness and tails. Longitudinal bin widths are 0.02 for electrons and 0.025 times the measured parallel standard deviation for protons. At the end of fall only, feed these fresh bins to `TPSOnset.frozen_state` (electron bandwidth 0.35; measured Gaussian ions), then `prepare_response` and `pole`. The no-beam control suppresses only the *perturbed* beam susceptibility. Report the signed Penrose integral `P` at resolved local minima in the positive acoustic window `[0.025,0.06]`; `P−K²` is also recorded. An absent minimum is not zero. Growth is `K Im(z)` in `ωpe` units, not a fit to time history. Neither the pole nor the margin is a full-spectrum stability proof.

### Provenance

Physical input root: the read-only `priority3_complete` package. Consult `kinetic_transition/REGENERATION.md`, recipe metadata and `exploration_next/finite_mass/src/{open_box_observed.py,open_box_branch_observed.py,fast_collisions.py,collision_kernel.cpp,heat_kernel.py,finite_mass.py,collision_base.py,marginal_observer.py}` for the split, model, event and observer definitions. The Julia implementation uses the particle mass ratio `1836.15267` from `finite_mass.py`; the frozen response uses the driver's `bath_proton_mass_ratio` (the convention of `TPSOnset`). Neither the archived scattering table nor particle or pole files enter generation. The SHA-256 pins for **both** NPZ and metadata bytes are in `driver.py` and copied into each run. Seed 744 uses `exploration_next/mirror/bath2_r016_branches/cut160_fall0.3.npz` for preparation; 746 uses `r016_fall_sensitivity/cut160_fall0.15.npz` (under the same `mirror/`). Their fast-fall branches use the latter driver. A prefix hash checks *all* already executed current/density/bath knots before restart. Numerical recipe source hashes for identifying the archive editions:

| archive file | SHA-256 |
|---|---|
| `open_box_observed.py` | `a2f33ea7e07acc5bf7b2bc47baee37a6ef74be2aec96330d6ae8aad5a31a00c5` |
| `open_box_branch_observed.py` | `9b319107e97f8ab3a27a3ec8fc2600e0484552c2ffbedc54a92bb3b74870a56c` |
| `fast_collisions.py` | `920b4293174dc727b7750d91f015c9e0f0479ab1d6f443aa4e1700ea7707eb45` |
| `heat_kernel.py` | `c3d8cd5473a23dfc476920f29fb6f9752591362e5148ffbdc1a79f1980b9fd3b` |
| `collision_kernel.cpp` | `e508de2cb073dc9a30b00ad938c3869b2fdda86011c9927b60fea980e82deb03` |

## Run from the Julia package root (bash)

Use a matching package Manifest and a Python with NumPy for generation, NumPy + SciPy + `tomllib` for independent verification. Choose an existing evidence directory **outside the repository and paper archive**. Every generator requires a *new* output directory. `run.toml` records physical constants, grid, code and input hashes; `complete.toml` is published only after all required records are produced. Failed/partial output is evidence, not a valid restart by directory name alone.

```bash
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 JULIA_PKG_OFFLINE=true OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHON=/path/to/verified/venv/bin/python
R=/path/to/read-only/PLASMA/priority3_complete
E=/path/to/unused-or-existing/evidence-parent
B=benchmark/tps_papers/prepare
J=(julia --startup-file=no --compiled-modules=existing --project=.)
"${J[@]}" test/test_tps_prepare.jl
"${J[@]}" "$B/generate.jl" all "$R" "$E/small" 744 4096
"$PYTHON" -B "$B/verify.py" "$R" "$E/small" > "$E/small-check.json"
for s in 744 746; do
  "${J[@]}" "$B/generate.jl" all "$R" "$E/seed$s" "$s" 200000
  "$PYTHON" -B "$B/verify.py" "$R" "$E/seed$s" --paper > "$E/seed$s-check.json"
done
```

Nominal preparation runs to τ=160 at maximum step 0.04 (early turn-on events and integer-time observers); the fall runs to τ=160.4 at maximum step 0.0025 with the interpolated zero as an actual boundary. The archive's other recipes use `745 100000` or `747 200000` at preparation step 0.02; the same CLI selects those steps. `generate.jl prepare R NEW SEED NREF [PREP_DT]` stops at the cutoff. `generate.jl branch R CHECKPOINT NEW history|reset FALL DT` restores an owned matching checkpoint. Use the nominal preparation steps to land on the observation schedule; fractional branch observations must be existing integration nodes. No observation interpolates particles.

```bash
CP="$E/seed744/preparation/states/tau_0160.000000"
"${J[@]}" "$B/controls.jl" "$R" "$CP" "$E/controls744"
for c in halfstep original slow; do
  "$PYTHON" -B "$B/verify.py" "$R" "$E/controls744/$c" --branches-only --prepared "$CP" > "$E/$c-check.json"
done
for s in 744 746; do
  "${J[@]}" "$B/spectrum.jl" "$R" "$E/seed$s" "$E/seed$s-spectrum"
  mkdir "$E/seed$s-conditional"
  for m in history reset; do
    offset=150; if [[ $m == reset ]]; then offset=250; fi
    "${J[@]}" "$B/bootstrap.jl" "$R" "$E/seed$s/$m" "$E/seed$s-conditional/$m" 200 "$((1000*s+offset))"
  done
  "$PYTHON" -B "$B/verify.py" "$R" "$E/seed$s" --paper --spectrum "$E/seed$s-spectrum" \
    --conditional "$E/seed$s-conditional" > "$E/seed$s-final.json"
done
```

`halfstep` is fall 0.15 at ramp step 0.00125. `original` is fall 0.3, step 0.005; `slow` is fall 0.5, step 0.0025. Changing the fall requires the actual corresponding physical driver, not a renamed time axis. All have both branches and continue 0.25 past fall. The optional spectrum continues over the published 135-point K grid in both directions from 0.14, including no-beam controls. The optional conditional interval is **only** for the end-of-fall acoustic minimum: resample each fresh species' 3V markers with replacement and restore its full covariance by symmetric matrix powers, then reconstruct anew; record actual margins, missing counts and equal-tail quantiles. It does not include interacting-marker correlations, smoothing bias, model uncertainty or a crossing-time interval. An independent random stream and a separate directory are required for these diagnostics.

## Output and verification boundaries

**Consumption contract (stage completion v2).** Treat a missing `complete.toml` as incomplete. Require `schema = "tps_prepare_complete_v2"`, and SHA-256 of the **exact bytes** of `run.toml` equal to `run_sha256`, before decoding those bytes. The bound run schema is still `tps_prepare_run_v1`. Require the expected `mode`, `seed`, `nref`, `start`, `dt_max` and physical recipe/driver hashes. For a histogram-only consumer, compute the expected filename from the requested physical time, require its exact bytes to match `histogram_sha256[basename]`, then check observer schema, time, counts and realized densities. Checking a histogram against a completion without authenticating the run can silently select the wrong experiment. A SHA binding is an integrity check, not a digital signature; pin the completion digest from the checked receipt if the directory is not trusted.

The completion contains `steps`, `end`, `elapsed_s`, complete `observation_times`, `capture_times`, `trace_sha256` and `histogram_sha256`. The mapping `checkpoint_sha256["tau_%011.6f"]` binds the corresponding `states/.../checkpoint.toml`; its `[sha256]` maps `e.f64le`, `i.f64le`, `rng.jls` to their exact byte digests. Every branch binds `response_sha256`; reset alone binds `reset_sha256`. The branch run's `[prepared_from]` records the cutoff manifest digest and its origin, and the branch's initial checkpoint must reproduce that digest. The completion publishes last by renaming a finished temporary file. Consume only the data named in the receipt. Downstream spectrum and bootstrap products additionally name the run hash(es) of their inputs.

**Historical v1 is not v2.** Do not copy, rename or backfill a completion on checked old data. Old unbound v1 history is useful as an explicit comparator (`verify.py ... --branches-only --prepared CP --historical-pair PATH_TO_OLD_SEED`). New consumers reject it as an authoritative input. A single migration path permits starting a **new** branch from a previously independently checked v1 preparation: supply its separately recorded cutoff `checkpoint.toml` SHA-256 as the final positional argument of `generate.jl branch`. This pins the entire marker/RNG/ledger state, not the v1 run/receipt pair. Without that explicit pin a v1 preparation is rejected, and it is never presented as a bound run. See [CHECKED.md](CHECKED.md) for the historical verification revision.

`histograms/tau_0160.150000.toml` contains `e` and `i` groups (`counts`, `edges`, `mean`, `variance`, `mean3`, `covariance`, `skewness`, `extrema`), realized densities/counts, current and actual time. `states/tau_*/` holds **little-endian Float64 xyz triples** for each species, metadata, RNG and SHA-256. Raw arrays are not placed in the repository. For example, NumPy can open `e.f64le` as `np.memmap(path, '<f8', 'r').reshape(-1, 3)`; Julia is column-major `3 × N`. Resume only trusted local checkpoints: the serialized Julia RNG is version-specific and checksums protect integrity, not malicious deserialization. The trace contains every integration step, not just the observations. Branch captures are at cutoff, zero and comparison/fall times; preparation retains a full cutoff checkpoint plus 165 compact histograms.

`verify.py` reopens the read-only physical driver and checks the actual time mesh, count rounding, branch ancestry, current, energy, source work and covariance against the files, re-bins raw markers wherever retained, checks full-covariance reset invariants/unchanged ions and RNG, and independently evaluates the complex residual using a Faddeeva Gaussian transform and **energy/pitch-first** quadrature of the relativistic reflected beam. `--paper` is opt-in and only for the nominal full-count cases: compare signed margins, growth, CDFs and covariance to independently archived results. Model checks reject missing/bad data; a different sampled physical sign remains visible, not tuned away or counted as deterministic failure. See [CHECKED.md](CHECKED.md) for the measured cases and limitations.
