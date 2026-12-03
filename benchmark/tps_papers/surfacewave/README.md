# Specular surface waves: SVC Figures 1–5

`HybridPlasmaPIC.TPSSurfaceWaves` computes the kinetic response of a specified positive Gaussian mixture. This is a linear half-space/bulk verification model, not a PIC wall or a smooth-layer simulation. Figure 6 is separate. **All production data here are calculated in Julia.** There is no call to the paper archive, Python, a saved root catalog or a fitted response in the generator.

## Reproduce

From the package root, with the package environment already instantiated:

```bash
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 JULIA_NUM_GC_THREADS=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 JULIA_PKG_OFFLINE=true
B=benchmark/tps_papers/surfacewave
# OUT and PEAK_CHECK must be NEW paths with existing parents, outside the checkout.
# SVC is the read-only surface_velocity_correlations archive. The verifier needs
# NumPy, SciPy and mpmath in PY (for the audit environment use plasma_audit/venv/bin/python).
J=(julia --startup-file=no --compiled-modules=existing --project=. --heap-size-hint=800M)
"${J[@]}" "$B/generate.jl" "$OUT"
"${J[@]}" "$B/verify_peak.jl" "$OUT/stability" "$PEAK_CHECK"
"$PY" -B "$B/verify.py" "$OUT" "$SVC"
"$PY" -B "$B/test_broad.py"
"$PY" -B "$B/tps_evidence_failures.py" "$OUT" "$SVC"
"${J[@]}" -e 'include("test/test_tps_surface.jl"); include("test/tps_surfacewaves.jl"); include("test/tps_surfacewaves_tensor.jl")'
```

The aggregate generator runs stages serially and publishes a directory only after success. To run a single calculation, use `"${J[@]}" "$B/STAGE.jl" NEW_STAGE_DIR`, with `STAGE` one of `equilibrium`, `longitudinal`, `pulse`, `maxwell`, `stability`, `continuation` or `covariance`. `panels.jl FRESH_STAGE_ROOT NEW_PANEL_DIR` only postprocesses fresh Julia results; none of its output feeds a solver. Verifiers open the archive read-only and compare arrays, coordinates, signs and refinement data. The failure test corrupts disposable copies of **fresh stage outputs only**. No PDFs, large generated tables or archive files belong in git.

## Render the six figures from native results

After verifying the wave, local-peak and [layer](../layer/README.md) outputs, run:

```sh
"$PY" -B "$B/render.py" "$OUT" "$PEAK_CHECK" "$LAYER_OUT" "$NEW_FIGURES"
"$PY" -B "$B/test_render.py"
```

The optional renderer uses NumPy and Matplotlib to produce six vector PDFs (with a rasterized joint-distribution map). It reads 16 Julia tables, not manuscript PDFs, NPZ files, or archived figure coordinates. The renderer checks plotted abscissae against the prescribed grids; the growing traces end at a solved marginal within the next mesh interval, not at a fixed row count. `receipt.json` binds the input and PDF bytes. Lines and symbols distinguish the causal field from pole decay in Fig. 3 and the two finite-width layer meshes in Fig. 6. The zero-width point is the independent specular integral. This is postprocessing, not another solver or a replacement for the physics checks above. Choose a new directory outside the inputs and repositories.

## Inputs and conventions

- Physical model: *Surface-Wave Sensitivity to Velocity Correlations at Zero Bulk Current and Heat Flux*, theory and figure captions in `paper/paper.tex`. The binomial weights, normal variances, alternating tangential drift and thermal variance are from the `TPSSurface.MatchedFamily` equilibrium. The reference implementations of the prescribed observables are `code/{kinetic_surface,generate_results,time_response,make_figures}.py`. Surface data and the transient use exp(+iωt): **positive Im ω means damping**. Angles are from the tangential drift axis toward the normal. Temperatures are variances, not most-probable speed squared.
- Discretizations: generate the prescribed geometric meshes from endpoints and counts in `code/reference/published_wavenumbers.py`; no copied K arrays, fitted poles or output amplitudes. Use the angle, K-bracket and material parameters of `code/reference/{correlation_selected_gate,refine_instability_branches,correlation_bulk_nyquist}.py`. The primary broad scan uses 13 angles × 29 wave numbers. The three plotted branches start with a 25-point geometric mesh and a 161-point linear mesh sharing one endpoint; they stop **after** solving the first negative-growth point. The three wave-number maxima in `branch_mesh.jl` are discretization endpoints, not marginal roots.
- Maxwell checks: `code/reference/{correlation_fullwave,heatflux_bulk_stability,mobile_ion_check,correlation_continuation_gate}.py`. Bulk tensor and stability diagnostics use exp(−iωt): **positive Im ω means growth**. The TM surface routine conjugates to the public surface convention. The selected state is `p=2, U=0.65, d=0.9`; the separate full-wave baseline uses `U=0.5, d=0.75`. Electron-only TM and the fixed/mobile-ion ES check are distinct. The homogeneous stability calculations include kinetic ions, `μ=1/73440`, `Ti/Te=1/3`, `c/v₀=400`; the Penrose comparison also uses `Ti/Te=0.5, 1`.

## Data and verification map

| Figure or control | Fresh output | Numerical check |
|---|---|---|
| 1: distribution | `equilibrium/joint_difference.csv`: rows `vx`, columns `vy`, headerless; both axes are `marginals.csv:v`. Normal, parallel, and conditional **velocity density**, correlated and factorized. | Entire 401² signed difference and marginals against independent Gaussian products. `moments.csv` includes every 3V tensor index through `2p+1` for `p=2:8`, including the first unmatched odd moment. |
| 2: surface, oblique and hierarchy | `panels/fig2*.csv`; underlying signed roots and leading projection in `longitudinal/{dispersion,bulk}.csv`; coefficient pairs in `equilibrium/hierarchy.csv`. Absolute values for log plots can be taken from the signed data. | Integrate `A0,A1` from the zero-k susceptibility and its frequency derivative on the entire positive q axis, doubling q and ballistic-time order. A cold-subtracted time integral resolves the origin. Cross-check both time conventions at resonance and on the imaginary causal axis. Newton solves of ε=0 use the cold branch; 48-digit independent dielectric residuals check **all** 144 Langmuir roots. Tiny bulk damping need not be resolved in binary64. |
| 3a: loss spectra | `longitudinal/spectrum.csv`, `peaks.csv`: 1,200 loss samples per sign/state; maxima and both half-height roots solved independently of the sampling grid. | Compare all six spectra and their widths; reversing drift assignment swaps signs and the factorized spectrum is reciprocal. |
| 3b: post-pulse | `pulse/{slow,base,fine,qcheck}.csv` (time, full complex drive and signal), `fits.csv`; `panels/fig3b_*.csv` give measured amplitudes normalized at 80 and separate pole-only markers. | Advance the causal trapezoidal Vlasov memory equation. Finite polynomial reciprocals by Newton doubling give the same causal solution as direct history summation; FFTs only multiply polynomials. Three dt grids (0.1, 0.05, 0.025), a separate normal-quadrature check (160/320), and a direct stepping unit test. Three complex-exponential fits per trace are post-hoc diagnostics, **not** how the traces are generated. |
| 3c: retardation | `panels/{fig2a_3c_electrostatic,fig3c_maxwell}.csv`, `maxwell/tm.csv`. | Specular q integral of the tangential component of **the inverse full Maxwell tensor**. Includes anisotropic drift coupling and evanescent vacuum projection. Integrate the Gaussian response directly (kinetic moment expansion in the large-phase-speed asymptotic sector). Compare 72 full complex matrices to a 60-digit Cartesian assembly and separately to a direct 3V integral in a unit test. `ions.csv` resolves ES poles with kinetic ions on their own q scale, and with zero ion mass ratio. |
| 4: correlation amplitude, thermal spread | `panels/fig4*.csv`, `longitudinal/controls.csv`. | Independently solve both signs for every `α` and every `(U,d)`. Compare the signed differences and ratios; `covariance/` covers `U=0`, `d=0`, and physically shifting every component for two common velocities (poles and off-axis denominators). |
| 5a: growing branches | `stability/{detected,branches,extrema,static}.csv`, `panels/fig5a_growth.csv`; `verify_peak.jl` writes the independent local K/angle maximum and the null eigenvector powers from a separate full 3×3 eigensolve. | Count both analytic mode factors on bounded complex-phase rectangles, using the first contour moment to seed isolated roots. Independently recount the finite rectangles with Gaussian velocity-pole moments and SciPy’s Faddeeva function, including positions where neither catalog reports a root. Continue each plotted hybrid branch, retrace with doubled quadrature, and solve peak and zero-growth endpoints. Compare perpendicular marginality to a separate static equation. Never join interpolated growth estimates. |
| 5b: time scales | `stability/timescales.csv`: separate unit-amplitude evolutions for both surface modes and detected bulk growth. | Compare each time series and the local peak on the displayed branch to the archive and the independent fastest-detection check. |
| Stability/continuation controls | `stability/{broad,nyquist,penrose,minima_counts}.csv`; `continuation/strips.csv`. | 65 probe-band K/angle contours, positive control and four denser rechecks. Compare all sampled electron-ion Penrose minima. For each of 12 signed TM poles, check both bulk mode windings from the retarded real axis through the pole, with 701/1,401 normal wave numbers and independent frequency/ballistic orders. |

## Interpretation of measured differences

The broad search intentionally does **not** replay a multistart root catalog. It counts zeros in `−2 < Re(ω/K) < 2`, `10⁻⁸/K < Im(ω/K) < 1.5`. In the checked run it found 114 growing roots at the 377 sampled angle/K pairs, including all 110 archived detections. The four additional detections (at 60°, 67.5° and 90°) are additional **wave numbers on branches**, not four new instability mechanisms. Their independent full-tensor residuals were below `1.8e−13`. The largest detected growth was `0.0003713448777 ωₚ`, not a bound on unexamined modes. At that frequency the independent wave-matrix eigensolve gave a relative null residual of `2.40e−14`, with longitudinal/transverse powers `0.6465/0.3535` and zero ordinary component. The post-pulse signal was not exactly exponential: the largest finest-step relative fit residual was `0.00116`. These differences are preserved rather than clipped or adjusted to the published figures.

The checks apply to this specified linear equilibrium and finite grids, contours, boxes and fit windows. They do not establish stability at all wave numbers, a complete unbounded root classification, a nonlinear evolution, or a proof about the smooth layer.
