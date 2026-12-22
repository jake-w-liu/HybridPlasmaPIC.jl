# P2: independent initial-value test of the open modes (Fig. 4)

Measured outcomes, including the failed pilot and one-parameter refinements, are in [MEASUREMENTS.md](MEASUREMENTS.md).

This is a *time-domain* test. `TPSOpenPulse.pulse_model()` and `step!` construct and evolve the state without reading any files, eigenvalue, eigenfunction, impulse response, saved operator, Python geometry, or reference trajectory. The only Laplace shift in a step is the positive real `s = 2/dt`. The frequency-domain open roots and five-field vectors are read by **`compare.jl` only**, after the independent amplitude-ranked DMD candidates have been written. The comparison uses freshly generated `p2modes/native/coarse_{-1,1}_em/open/` results, not archived paper modes.

## Physical and numerical experiment

- Source: P2 Table I from `TPSTrapped.reference_source()` and `TPSOpenKinetics.orbit_model()`: `L=32, vt=1/52, Ωc=1.5, ky=.35, Φ0=110, n∞=.002, A=.1, kb=3.2`, energetic center fraction `.005`. In `off` **only** the compact distribution amplitude is set to zero. The potential, localized cold amplitude, passing incident measure and trapped plateau are unchanged; the compatible ion density therefore changes. Both ion minima are checked from Poisson compatibility. This is not `reference_source(beam_fraction=0)`, which would renormalize the cold component.
- Initial condition: the orthogonal DG projection of `1e-10*cos(3x)*exp(-(x-.7)^2/8)` into `Bz`; zero `Ex,Ey,Ez,Bx,By` and zero *every* kinetic coefficient. No RNG. The pulse is not parity-pure. Reflection signs are `(-,+,+,+,-,-)` with a polynomial `(-1)^ell`. The two parity midpoint field systems are solved separately; their sum advances the generic pulse and its single set of particle states. By linearity either folded history equals evolution of that sector alone (tested against separate full-particle runs). It is **not** two statistically independent trials.
- Two length-60 leads extend the source to `[-76,76]`; each has 24 undamped, 32 sine-squared ramp, 4 at rate `.5`. Same cell-midpoint rate for fields and all passing perturbations. Trapped orbits and localized Hermite core are supported on the original source; both signed passing ray families are computed across the entire domain. Remote field flux is characteristic-upwind with zero incoming; passing inflow is zero, not periodic. Trapped waves wrap for their full orbit period.
- Space and time: `paper` uses 24 source + 90 lead cells, kinetic DG degree 5, Maxwell 7, orbit degree 5 on 2 subcells, order-10 energy integration on panels of max width 5, 32 geometry nodes, 24 signed half-range velocity nodes, parallel Hermite order 32, perpendicular total degree 2, localized Hermite absorber `2(h/31)^8`. Fourfold subdivision **exactly restricts** each original orbit polynomial; it refines the *stored phase state*, not the equilibrium. Field restriction / current prolongation are adjoints in the orthonormal spatial basis.
- A single field Schur complement at `s` eliminates each midpoint (no fitted convolution). A causal leg sweep maps coefficient sources to **moments**. For leg duration `τ`, each degree `k` state is updated by `g_new = -g_old + 2 (2k+1)/τ [s R(g_old)+R(drive(Fmid))]`. The localized block-Hermite solve retains its stored channel states in the same midpoint rule; all six Maxwell fields advance. `Fnew = 2 Fmid - Fold`. Diagnostics independently observe old/new *particle* coefficients for current and charge rather than using a Schur residual as the measurement. Continuity and Gauss use 64 continuous normalized sine tests (and their analytic derivatives) vanishing at the two source faces. Energy uses `||F||²/4`, work `Re(EᴴJ)/2`. An algebraic field/energy balance is **not** a continuum charge-constraint certificate.
- `phase1` changes only fourfold phase subdivision to 1; `field5` changes only Maxwell degree to 5. `lean` jointly reduces several kinetic quadratures, retaining the same source cells and enriched Maxwell space. `pilot` is a deliberately underresolved diagnostic (N=8, field/kinetic degrees 3/2, Hx=8, perpendicular degree 1, 8 parallel nodes). It is useful for direct trajectory-vs-trajectory checking, not a substitute for the manuscript evolution. All settings are explicit in `evolve.jl`.

## Run and independently check

From the repository root with the local Julia project resolved (`FFTW`/stdlib only beyond the existing package):

```sh
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 JULIA_PKG_OFFLINE=true
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_HEAP_SIZE_HINT=1400M
J=(julia --startup-file=no --compiled-modules=existing --project=.)  # bash
B=benchmark/tps_papers/p2pulse; E=/path/to/new/evidence; mkdir -p "$E"
"${J[@]}" "$B/evolve.jl" paper on  .5 600 "$E/paper_on"
"${J[@]}" "$B/evolve.jl" paper off .5 500 "$E/paper_off"
for p in on off; do "${J[@]}" "$B/extract.jl" "$E/paper_$p" "$E/dmd_paper_$p"; done
# O is the separately generated native coarse open-mode evidence directory.
"${J[@]}" "$B/compare.jl" "$E/dmd_paper_on" "$O/coarse_-1_em/open" "$O/coarse_1_em/open" "$E/cmp_paper"
python3 -B "$B/check_band.py" "$E/paper_on" "$E/paper_off" "$E/dmd_paper_on" "$E/dmd_paper_off" "$E/band_paper.json"
MPLBACKEND=Agg python3 -B "$B/figure.py" "$E/dmd_paper_on" "$E/dmd_paper_off" "$E/cmp_paper" "$E/figure4.pdf"
"${J[@]}" test/verification/tps_open_pulse.jl
"${J[@]}" "$B/test_scripts.jl"
```

Use `pilot on/off .5 500`, `lean on/off .5 600/500` in the same way. Use `field5 on .5 600` and `phase1 on .5 600` for the one-parameter comparisons. Each output directory must be new; incomplete files have no success flag. No paper or preceding run is a generator input. The raw file consists of consecutive source snapshots (one per normalized time unit) of 6 component-major complex128 arrays: degree fastest, then cell, then component. `run.toml` gives dimensions, finite physical parameters, threads, durations, raw SHA256, Julia version, peak process RSS and source state sizes. Tested on little-endian hardware.

For a direct independent cross-check on both fresh pilot runs, `independent_steps.py READONLY_PRIORITY2_RESEARCH $E/pilot_{on,off} --duration 80` (one directory per invocation) uses a pinned source-only import closure; temporary C++ builds and all Python imports occur **in scratch**. No source solver outputs are read. This check needs SciPy and `np.longdouble` with more bits than binary64 (here: `arch -x86_64 /private/tmp/plasma_audit/venv_x86/bin/python -B`). On macOS the production driver's Linux-only `/proc/self/status` **display** is disabled; its numerical path is unchanged. This is validation only; neither pulse generation nor DMD uses Python. The optional PDF renderer uses Matplotlib and the independent time-band remeasurement uses NumPy.

## Analysis and outputs

`extract.jl` checks the raw digest/completion flag and fits a new transition map on each parity's six folded source fields. A least-squares linear growth trend of log norm preconditions the snapshots. Exact DMD uses a truncated SVD (relative floor `1e-12`), admits all multipliers before amplitude ordering, restores the trend in `η`, and reports `λ=(2/dt)tanh(η dt/2)`. Requested ranks 20,30,40,60,80 and final windows 150,200,250,300 give 20 rank/window pairs. Positive-frequency candidates are ranked by final amplitude from the fit to the first snapshot in the window, not by agreement with a pole. Every candidate in the top eight is saved in `modes.csv` and a complex folded profile. `norms.csv` gives electric/magnetic norms relative to the same initial pulse; `band.csv` is the positive **and** negative frequency band `.8–1.05` (mapped back to sampled frequencies), measured with a length-128 Hann window every 20 time units.

`check_dmd.py RAW_DIR EXTRACTED_DIR` independently recomputes the principal window with SciPy (a different SVD driver and least-squares solve), then matches the eight candidates and compares their folded profiles without using a pole.

`compare.jl` consumes the frozen candidates and the independently computed roots. It reconstructs the omitted open `Bx=-i ky Ez/λ`, folds both six-field vectors and compares their normalized Hermitian overlap after dropping only high Maxwell degrees on the pulse. `overlaps.csv` retains the amplitude rank and distances of **all** candidates; the principal post-hoc choice is nearest among the initial eight, rank 40, final 300. The plotted phase-aligned pulse keeps all Maxwell degrees. `gaps.csv` retains all 20 growth-gap results. `check_band.py` remeasures window amplitudes directly from each raw field array, rejects unequal passive settings or pulses, and reports ratios/slopes on identical time centers. These finite-time band trends are not a proof that no other unstable modes exist.
