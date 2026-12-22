# P3 — prescribed-current nonlinear Fourier–Vlasov continuation

Generate the local wave calculation, not the earlier particle preparation or a device model. Start from the **seed-time** observed parallel histogram and covariance, driver metadata, and prescribed complex Fourier coefficients. No result record, figure file, reference field, diffusivity, fitted saturation level, or sampled final distribution enters generation. The wave-free continuation is also new. `primary.py` decodes pinned NPZ/JSON and reconstructs velocity **grid coordinates and integration weights only** (NumPy, to align with the quadrature-weighted supplied beam seed). The mixture, moments, relativistic susceptibility marginal, inflow, collision projection, nonlinear solve, resolved work and panel arrays are Julia. No Python wave solver runs.

## Generate

From this checkout's package root, with an offline matching Julia manifest. `P3` is the read-only `priority3_complete` archive. **Use new, private, external output directories.** Do not commit the decoded inputs, binary state, or papers. Run only the desired cases, preferably one at a time on a shared machine.

```sh
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 JULIA_PKG_OFFLINE=true PYTHONDONTWRITEBYTECODE=1
export PYTHON=/path/to/python-with-numpy-scipy
B=benchmark/tps_papers/nonlinear
j() { julia --startup-file=no --compiled-modules=existing --project=. "$@"; }
# $OUT must exist; $P3 is not writable.
"$PYTHON" "$B/primary.py" "$P3" history standard "$OUT/input-history-standard"
"$PYTHON" "$B/primary.py" "$P3" history positive "$OUT/input-history-positive"
"$PYTHON" "$B/primary.py" "$P3" reset   positive "$OUT/input-reset-positive"
"$PYTHON" "$B/primary.py" "$P3" history fine     "$OUT/input-history-fine"
for c in reference positive_history positive_reset half_amplitude time grid harmonics diffusion2; do
    case "$c" in
      positive_history) i=history-positive;; positive_reset) i=reset-positive;;
      grid) i=history-fine;; *) i=history-standard;;
    esac
    j "$B/generate.jl" "$OUT/input-$i" "$OUT/$c" "$c" || exit 1
    j "$B/panels.jl" "$OUT/input-$i" "$OUT/$c" "$OUT/panels-$c" || exit 1
done
j "$B/work_table.jl" "$OUT/work_table.tsv" "$OUT/reference" "$OUT/time" "$OUT/grid" \
    "$OUT/harmonics" "$OUT/diffusion2" "$OUT/positive_history" "$OUT/positive_reset" "$OUT/half_amplitude"
```

The recipe and archive input identities are in `primary.py` and `load.jl`. The case matrix follows `exploration_next/quasilinear/fast744_fixed_endpoint_manifest.json` and the seed lineage in `kinetic_transition/compact_inputs/wave_initialization_manifest.json`. The velocity discretization matches `kinetic_transition/src/compact_wave.py` and `exploration_next/quasilinear/{ce2,radau,time_dependent_recorded,common_positive_seed}.py`; `paper/sections/wave_model.tex` specifies the equations. Grids and primary files are explicit, not discovered by searching for a matching answer.

| Case | Nodes per ambient species | Positive modes | max plasma step / advection fraction | Change from reference |
|---|---:|---:|---:|---|
| reference | 16,385 | 8 | 400 / 0.8 | retained histogram, derivative seed |
| positive_history / positive_reset | 16,385 | 8 | 400 / 0.8 | identical nonnegative common seed, respective observed branches |
| half_amplitude | 16,385 | 8 | 400 / 0.8 | **all** complex perturbations at half amplitude |
| time | 16,385 | 8 | 200 / 0.4 | temporal refinement |
| grid | 32,769 | 8 | 400 / 0.8 | velocity refinement; smaller advection limit |
| harmonics | 16,385 | 12 | 400 / 0.8 | retained harmonic extension; same first four seeded modes |
| diffusion2 | 16,385 | 8 | 400 / 0.8 | twice both projected diffusion coefficients |

### Numerical and physical contract

* Density-weighted `f` and `g`; lab velocity grids, zero exterior ghosts (endpoints are degrees of freedom). The supplied positive modes multiply `exp(+imφ)`, so conjugate for the paper convention `exp(-imφ)`. No phase rotation is used when comparing. Energy is `Σ|E_m|²` over positive modes, not twice that sum.
* At times in the end-of-pulse window, number/current integrate the causal elastic mirror's incident flux and delayed reflected flux in **energy and pitch**, not the response-weighted beam susceptibility. For nonzero modes integrate continuous `H` split at loss-cone and retarded-time energy boundaries, differentiate shape-preserving cubics and integrate with three velocity nodes per panel. The passive kinetic beam perturbations (already weighted) contribute `−∑(v−wf)g_b` to modal current, but `−∑v g_b` to laboratory work. Their evolving perturbations are not prescribed time traces.
* Electron inflow is a normalized, zero-lab-drift Gaussian at the measured central temperature. Inject its density increment in two halves. Independently advect both wave-free populations to the two Radau stage times under the same target current. Mean diffusion acts on the **departure** from that reference; modes diffuse directly. The coefficient uses the conditional Gaussian relative-velocity scattering projection, not a nonlinear Landau collision simulation.
* Two-stage L-stable Radau IIA. Diagonalize its stage matrix; use tridiagonal resolvents for streaming/diffusion. The transpose-resolvent applied to the moving-current quadrature closes a two-by-two Ampère field Schur complement per mode. Iterate **all** signed retained ambient harmonics, mean feedback, and the imposed-current constraint; advancing the linear passive beam does not discard ambient nonlinear terms. Stop exactly at the driver corner and endpoint. Rejected Picard/negative-mean steps do not mutate the physical state; the bounded retry halves `h` with a logged reason. There is no clipping or moments repair.
* Stage-weight lab work (ambient mean, ambient modal, prescribed beam), source energy and diffusion. A separate nonnegative Radau field-energy loss is not heating. Compute excess work both directly from `(E0−Eref)*J` and by subtracting the two mean-field works. A curvature-corrected all-phase positivity certificate refines the triangle bound when necessary. Keep the reset's signed raw number, but do **not** infer its sign or divide by it when below the energy-resolution floor.
* New run directory only. `history.tsv` contains measured intermediate values (including the exact corner); `status.toml` distinguishes `completed`, `running`, `step_limit`, and `inadmissible`. On exhausted, logged nonlinear retries the last accepted state is marked `iteration_limit`, not completed. An exclusive sibling `.writer-lock` prevents concurrent resume; a hard crash can leave the lock: only remove an abandoned lock after checking the original writer is no longer active. The full rolling checkpoint is atomically replaced regularly. `generate.jl INPUT OUT CASE N` limits the **total** number of steps. To continue an interrupted or bounded run: `generate.jl INPUT OUT CASE 0 true`, with the same Julia version, code, input SHA and exact `run.toml` bytes and a **trusted local checkpoint** (Julia `Serialization`, never load a downloaded checkpoint). The saved state binds the physical case, including refinements and amplitude controls that share one primary input digest. Older checkpoints require their producing code/version; there is no relabeling or migration. Diagnostics flushed after the last checkpoint are preserved separately on recovery. A bounded prefix cannot pass endpoint verification.

## Verify separately

```sh
j test/verification/tps_nonlinear.jl
j "$B/test_scripts.jl"
j "$B/verify_seeds.jl" "$OUT/input-history-standard" "$OUT/input-history-positive" "$OUT/input-reset-positive"
j "$B/source_probe.jl" "$OUT/input-history-standard" "$OUT/source-reference.toml" reference
"$PYTHON" "$B/verify_source.py" "$P3" "$OUT/source-reference.toml"
# Repeat for each completed case with its matching input directory:
"$PYTHON" "$B/verify.py" "$P3" "$OUT/input-history-standard" "$OUT/reference" "$OUT/panels-reference"
"$PYTHON" "$B/verify_rates.py" "$P3" "$OUT/reference" "$OUT/panels-reference"
# Optional CONDITIONAL comparison, specifically not a new 3V baseline estimate:
j "$B/conditional_work.jl" "$P3" "$OUT/input-history-standard" "$OUT/reference" "$OUT/conditional.toml"
"$PYTHON" "$B/verify_conditional.py" "$P3" "$OUT/conditional.toml"
"$PYTHON" "$B/verify_matrix.py" "$P3" "$OUT/work_table.tsv"
```

The small system test independently assembles the full semidiscrete signed convolution, finite-difference matrices and implicit two-stage solution, and checks arrays, both frame conventions, work and charge. `verify_source.py` compares to independently integrated Gaussian collisions, exact angular susceptibility and the prescribed number/current history (not to the nonlinear result). `verify.py` reads held-out archive data **only after** completion, checks entire wave/field/work traces, direct endpoint quantities, complex phase-sensitive electron Fourier coefficients on the retained velocity slice and slopes against the pinned phase-space bundle. The exported figures' numeric data are `finite_work.tsv` (three panels) and `phase_space.tsv`/`slopes.tsv`. `slope_rates.tsv` evaluates the instantaneous wave-correlation and perturbation-diffusion contributions to the electron mean slope across native velocity nodes. Only `verify_rates.py` samples them at the held-out laboratory phase speed, checking both the interior profiles and the scalar rates. Neither term is inferred from an integrated work ratio; the two terms are not the entire slope equation. Raw binary arrays are column-major Julia `Float64` or `ComplexF64`, velocity varying fastest. The separate conditional report integrates the product of the new driver interpolation and piecewise-linear **archived conditional 3V force expectations** over the full interval, not just the post-corner subwindow. This comparison is not independent regeneration of the 3V collision baseline or of a frozen final-marginal eigenpole.

For budgeted bring-up, `generate.jl INPUT PREFIX CASE 1` and `verify_prefix.py "$P3" PREFIX...` check the full-grid first complex field step of a control; this is explicitly **not** its work-table endpoint. The two procedures have separate status guards.

See [CHECKED.md](CHECKED.md) for measured numerical errors and the scope of completed panel comparisons.

The assembled table also records the exact corner work and per-step right-endpoint wave-energy exposure. The matrix check compares each corner to the same arm's archived corner (floor, not sign, for the unresolved reset), and the integral's doubled-diffusion ratio to an independent trapezoid on held-out saved energy samples. For full trajectories the endpoint checker requires maximum energy error `<5e-12`, current/Gauss defects `<2e-12` and all-phase positivity to `2e-12`; it records the actual, generally smaller, errors. Sub-floor work is never reported as signed reproduction: its stricter pointwise comparison is preserved separately.
