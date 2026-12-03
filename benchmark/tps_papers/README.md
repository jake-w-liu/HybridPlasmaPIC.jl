# Reproduce data for the three TPS papers

Run `reproduce.py` from the package root, using an instantiated Julia project and Python with NumPy and SciPy. `PAPERS` is the parent of the unpacked research archives: `surface_velocity_correlations`, `priority2_research` and `priority3_complete`. Choose a **new** output directory under an existing, writable parent. Do not run in a paper archive. These are kinetic-response, equilibrium and evolution calculations, not calls through the hybrid PIC stepper.

## Default: four generators

```sh
python3 benchmark/tps_papers/reproduce.py "$PAPERS" "$NEW_OUTPUT_DIR" --refine
```

With or without `--refine`, this produces the [specular electrostatic poles](surface/README.md), [trapped-source equilibrium (Fig. 1)](trapped/README.md), [frozen dielectric poles](onset/README.md) and [linear field histories](onset_iv/README.md). `--refine` adds independent time-step and beam-velocity-spacing checks. Only four observed histograms and the driver metadata are passed to the onset generators; the surface and trapped generators take no paper inputs. All generators finish before reference comparison. The default runner writes CSV subdirectories, `checks/` reports and a `tps-paper-data/1` receipt. Both runners record the manifest selected by `--julia`, including a minor-version-specific manifest when present. They check its identity again before publishing.

## Extended studies: select the calculation

On Linux or macOS, use Python 3.11+ (also install mpmath for `surfacewave` and Matplotlib for the `p2-pulse` figure). `--study` **replaces** the default run; repeat it to combine studies in a single serial run. Use `--help` to see the studies supported by this checkout. No full census, particle preparation or nonlinear endpoint is run implicitly by the default command.

```sh
# Surface paper: specular Figs. 1–5 and smooth-layer Fig. 6
python3 benchmark/tps_papers/reproduce.py "$PAPERS" "$NEW_SURFACE" --study surfacewave --study layer
# Optional: render six PDFs from the newly checked surface tables (requires Matplotlib)
python3 benchmark/tps_papers/surfacewave/render.py "$NEW_SURFACE/surfacewave" \
  "$NEW_SURFACE/peak-check" "$NEW_SURFACE/layer" "$NEW_FIGURES"
# P3: predict first, then measure the withheld later states and score the crossings
python3 benchmark/tps_papers/reproduce.py "$PAPERS" "$NEW_FORECAST" --study p3-forecast
```

| Select with `--study` | What is generated and checked |
|---|---|
| [`surfacewave`](surfacewave/README.md), [`layer`](layer/README.md) | Distribution, response, pulse, stability and figure-panel data for the specular model; separately, eigenfields and refinement for the prescribed smooth **electrostatic** reflecting layer. |
| [`p2-modes`](p2modes/README.md) | Fresh open EM and Poisson branches in both parities on both grids. The EM branches continue through the instantaneous mirror and delayed X return. Check poles, fields, currents and traces; report work budgets and coarse/fine profile changes. Tracking a pair is not a spectral census. |
| `p2-pulse-pilot`, `p2-pulse` | Evolve an analytic magnetic pulse with the energetic population on and off. The underresolved pilot checks band amplitudes and blind mode extraction; it does **not** check the paper-grid result. The costly paper-grid study also compares the extracted modes afterward to freshly solved coarse open modes and renders Fig. 4. Both need the native pulse CLIs and a Git checkout for producer metadata. |
| `p2-corner`, `p2-census` | Choose one fresh determinant point or explicitly request the **full, costly** nested coarse contour. Only the latter requires a successful count; compare determinants at shared coordinates. Publication requires the independent inventory, winding and bounded-pole certificate (`p2-census-certificate.json`). Alternatively, [start a separately verified adaptive count from the finished first mesh](p2modes/ADAPTIVE_CENSUS.md); this does not certify the original nested sweep. None counts poles outside the rectangle. |
| `p2-conditional` | Generate the coarse EM pair and analyze **archived** full pulse histories and contour samples afterward. This is neither fresh pulse evolution nor a fresh census. Shared mode calculations run once when combined with `p2-modes`. |
| [`p3-prepare`](prepare/README.md), `p3-controls` | Two new 200k-marker preparations (744, 746), each with retained and reset branches. `p3-controls` additionally runs both full K spectra, 200 fixed-time conditional resamples per branch, and the seed-744 half-step and two duration controls. These are independent stochastic realizations, not bitwise replays. |
| `p3-forces` | Compute conditional collision, residence and bath fields from four full 3V snapshots per prepared branch. Integrate the mechanical work with the prescribed preparation current; this is not extra wave work. Requires the v2 force CLIs. |
| [`p3-field`](onset_iv/README.md) | Use the nominal prepared branches for all four linear field histories. Copy only the physical driver, branch run/completion records and end-of-fall histograms into the field input. The fresh dielectric poles and compact archive fits are **checks**, never field inputs. Always runs base, half-dt and half-dv. Requires the v2 preparation and prepared-field CLIs. |
| [`p3-forecast`](forecast/README.md) | Start from three **archived** initial observations and the driver. Score 36 prospective crossings against later observations. Does not regenerate the initial preparations. |
| `p3-prepared-forecast` | Generate the nominal retained histories for seeds 744, 746 and 747 (costly). Project the seed-time observation for each prediction. Only after all predictions finish, project the six same-run observation times per seed and score the 36 models. No archived histograms, margin signs or crossing fits enter a prediction. |
| `p3-prepared-wave-seed` | Construct one shared positive neutral wave seed from the fresh seed-744 retained/reset marginals at τ = 160.1125. Check positivity, phases and moments independently. No late snapshots, archived Fourier coefficients or trajectories enter the seed; this study **does not evolve a wave**. |
| `p3-prepared-wave` | Run both full nonlinear endpoints (τ = 160.155) from that same fresh 744 seed. After evolution, measure the two conditional 3V forces anew, then generate and check the phase-space, slope and finite-work panels. Reusing preparations does **not** reuse wave or force answers. Do not interpret a below-resolution signal as signed work. |
| [`p3-nonlinear`](nonlinear/README.md), `p3-nonlinear-matrix` | Start from **archived** seed-time marginals and prescribed Fourier seeds. Evolve and check reference, positive-history and positive-reset endpoints and panels. The matrix explicitly requests all eight full endpoints, including refinements and the work table. No prefix or sub-resolution reset signal counts as resolved signed work. |

The prepared-field and force studies normally generate their own preparations. To reuse **trusted, completed v2 runs** without claiming to have regenerated them, pass `--prepared-root DIR` where `DIR/seed744/{history,reset}` and `DIR/seed746/{history,reset}` contain the producer's bound outputs. The checker rejects unbound v1 runs. The output must also be outside `DIR`. Do not combine reuse with a request to generate preparations. There is no automatic cache or resume.

For `p3-prepared-forecast` with `--prepared-root`, each `DIR/seed{744,746,747}/` must contain both `preparation/` and its matching `history/`. Supply **independently trusted** history completion hashes, not hashes calculated from the directories you are about to check:

```sh
python3 benchmark/tps_papers/reproduce.py "$PAPERS" "$NEW_FORECAST" \
  --study p3-prepared-forecast --prepared-root "$DIR" \
  --history-pin 744 "$H744" --history-pin 746 "$H746" --history-pin 747 "$H747"
```

Use the digests of `history/complete.toml` from checked producer receipts. If the runner generates those histories itself, it seals them when the producing stages exit and passes those same pins to prediction, measurement and scoring. Combining with `p3-prepare` or `p3-controls` shares the 744/746 branches and adds only the missing 747 preparation.

For either prepared-wave study, the only required external branches are `DIR/seed744/{history,reset}`. The endpoint study also needs their 3V checkpoints to measure the forces. Pass `--prepared-root "$DIR" --history-pin 744 "$H744" --reset-pin 744 "$R744"`, using the two digests from checked v2 producer receipts. Without `--prepared-root` the runner generates both branches from a single 200k-marker preparation. Combining these consumers reuses shared preparations within the run.

### Cost, results and failure

The extended runner uses one Julia/BLAS/OpenMP thread per process and executes one lane command at a time. Full particle preparations, layer fields, two-grid modes, the contour census and especially the nonlinear matrix can be expensive on a shared host; select only the scopes you need. See the lane READMEs for discretizations, dependencies and limits. Use `--julia PATH` to select an executable. For a smaller conditional calculation use `p3-forecast`; a determinant pilot or conditional pulse check cannot stand in for a completed native census or IVP.

`p2-modes` requires independent paired-power checks. The supplied-state nonlinear studies require endpoint slope-rate checks; the eight-case study also scores the complete work table against the separate reference after generation. The slope-rate check compares two instantaneous terms, not an integrated balance.

Keep the output outside both `PAPERS` and the checkout. Progress on stderr identifies a private sibling `.NAME.partial-…`. It retains stdout/stderr in `logs/`, primary projections in `primary/` when needed, and a JSON receipt in `receipts/` for each attempted stage. Generation takes place before scoring. A nonzero exit stops the run; inspect the named logs and choose a new path for another attempt. Neither an individual stage receipt nor an incomplete staging directory is a published result.

After **every selected** check passes, the runner hashes the artifacts and publishes the finished directory with one exclusive rename. A name collision leaves even an empty destination untouched. The runner checks for filesystem support before starting the calculations. Read `receipt.json` (`tps-studies/1`) for selected scopes, runtime, source and stage identities; read each scorer's stdout for measured agreements **and discrepancies**. To recheck stored bytes from the output directory, run `shasum -a 256 -c artifacts.sha256`. Passing a numerical check is not a claim to reproduce unselected studies, every manuscript observable, or a device experiment.

To test the orchestration without running the physics campaigns:

```sh
python3 -B -m unittest discover -s benchmark/tps_papers -p test_studies.py -v
```
