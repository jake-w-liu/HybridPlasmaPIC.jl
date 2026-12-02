# Forecast from fresh retained histories

Use the same short-time model as the [conditional compact-input experiment](README.md), but start from three new native particle preparations. There is no compact NPZ, crossing, fitted rate or spectral input to the fresh forecast. The prescribed beam constants come from the retained branch's bound run metadata.

The [checked native cohort](FRESH_CHECKED.md) records the primary margins, misses, missing cases and source receipts for one run of this procedure.

## Make the inputs

Use the [native particle producer](../prepare/README.md) with **v2 completions** (producer commit `45850ee1b8068957bf303e08dac11f107534c0f2` or a compatible version). A v1-only checkout cannot generate these branches; the forecast can consume already prepared v2 files from a separate producer checkout. Set `Nref=200000`: seeds 744 and 746 at preparation step 0.04; seed 747 at **0.02**. For each, restart its *own* cutoff checkpoint at τ=160 for a `history` branch, fall 0.15, ramp step 0.0025. Do not substitute a reset, half ramp-step, or another seed if the signs differ. If 747 is not already available, one preparation and one retained branch suffice:

```sh
# R = priority3_complete (physical drivers only); E = new writable evidence location
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$E/seed747"
B=benchmark/tps_papers/prepare/generate.jl
julia --project=. "$B" prepare "$R" "$E/seed747/preparation" 747 200000 0.02
julia --project=. "$B" branch "$R" "$E/seed747/preparation/states/tau_0160.000000" \
    "$E/seed747/history" history 0.15 0.0025
```

Obtain each **branch completion SHA-256** from a separately verified producer receipt (for example, `stage_complete_sha256` for the selected seed/history in a reviewed inventory, or `complete_sha256` from an independent `prepare/verify.py` stage check). Do not derive the expected hash from the branch file being admitted. Only this opaque digest, not the certificate’s spectral or work results, goes into input projection.

All branches must have a `tps_prepare_complete_v2` completion binding the exact `run.toml`, parent cutoff and histogram bytes. Fresh v2 preparations use the parent's own run-bound completion. The two historical native 744/746 cutoffs listed in `fresh_inputs.jl` also admit their pinned **preparation metadata** and checkpoint, but only as parents of newly completed **v2 branches**. A v1 **branch** cannot be upgraded by editing metadata. These local checks detect mixed or damaged artifacts; they are not signatures authenticating an untrusted producer.

## Predict before measuring

Here *prospective* describes the information available to the forecast, not a live wall-clock prediction. A v2 branch must finish before it publishes its completion record. The later particle and spectral data can already exist in the producer directory, but they are not copied into the initial view or opened by the predictor.

From the package root, provide each preparation and the matching retained history (they need not share a parent directory). Use a new `RUN` outside all inputs. The input projection is closed: `initial` contains the two run/receipt pairs and **only one histogram**, at τ=160.1125. The receipts contain schedules and opaque hashes, not future margin, field or pole values. Passing a whole branch, an observed projection, an extra file, a mislabeled time or a mismatched run to the fresh generator is an error.

```bash
F=benchmark/tps_papers/forecast
J=(julia --threads=1 --project=.)
# Supply real paths:
prep=("$PREP744" "$PREP746" "$PREP747")
hist=("$HISTORY744" "$HISTORY746" "$HISTORY747")
pin=("$SHA744" "$SHA746" "$SHA747")
seeds=(744 746 747)
for i in 0 1 2; do
    s=${seeds[i]}; c="$RUN/seed$s"; mkdir -p "$c"
    "${J[@]}" "$F/project_fresh.jl" initial "$s" "${pin[i]}" "${prep[i]}" "${hist[i]}" "$c/initial"
    "${J[@]}" "$F/generate.jl" --fresh "$s" "$c/initial" "$c/predictions"
done
for i in 0 1 2; do
    s=${seeds[i]}; c="$RUN/seed$s"
    "${J[@]}" "$F/project_fresh.jl" observed "$s" "${pin[i]}" "${prep[i]}" "${hist[i]}" "$c/held-out"
    "${J[@]}" "$F/observed.jl" --fresh "$s" "$c/held-out" "$c/observations"
done
python3 -B "$F/verify_fresh.py" "$RUN" \
    --case 744 "$SHA744" "$PREP744" "$HISTORY744" --case 746 "$SHA746" "$PREP746" "$HISTORY746" \
    --case 747 "$SHA747" "$PREP747" "$HISTORY747" > "$RUN/score.json"
```

Every seed runs the full three electron widths × four ion models with the original causal solver. The crossing scan ends at τ=160.15; profiles and measurements use **all six fixed times** through 160.175. The primary model has electron bandwidth 0.35 and measured Gaussian ions. `shape.csv` is the reference-seed (744) 41×41 surface; the other seeds contribute their own `boundary.csv`, not a second reference surface. Each product receipt binds its inputs, numerical sources and CSVs. There is no stopping rule based on agreement with a later sign.

## Read the score

The scorer requires exactly one entry for each manuscript seed, Python 3.11+, NumPy and SciPy. It checks each product against the original bound particle files, not just the projected directory. It recomputes the held-out phase and margin of **each reconstruction** from contemporaneous bins and moments using SciPy's Faddeeva function and independent energy/pitch integration. For each model the report gives all six kinetic `observed_P` values, the first adjacent nonpositive-to-positive pair, both endpoint margins, the prediction, and the time distance to the bracket in µs. Times are absolute `tau`, `tau_minus_cutoff` (the table convention), and milliseconds after cutoff. An empty CSV margin / JSON `null` is **no tracked minimum**. It breaks adjacency; it is neither zero nor stable. No observed bracket and no predicted crossing are distinct from an early/late prediction outside a measured bracket.

`separate_end_fall_spectrum` is a verification-only join to the same run and end histogram. The forecast crosses at `P=0`; it does not predict a signed growth rate at `K=0.14`, where the comparison is with `K²`. The narrower acoustic search and its pole are not inputs to the score. The marker point estimates in a bracket are not an onset uncertainty interval. Models of a single history reuse its markers, not twelve independent trials. Keep the conditional archive result and the fresh score separate.
